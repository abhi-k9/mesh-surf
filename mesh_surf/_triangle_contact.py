"""Exact triangle intersections on a common dyadic grid, with rounded output."""

from fractions import Fraction


def _lattice(a, b):
    """Embed the six binary64 positions in a single integer coordinate system."""
    ratios = [x.as_integer_ratio() for tri in (a, b) for p in tri for x in p]
    scale = max(d for _, d in ratios)  # all denominators are powers of two
    coords = [n * (scale // d) for n, d in ratios]
    points = [tuple(coords[i : i + 3]) for i in range(0, 18, 3)]
    return points[:3], points[3:], scale


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def _normal(tri):
    a, b, c = tri
    return _cross(_sub(b, a), _sub(c, a))


def _heights(tri, origin, normal):
    x, y, z = normal
    return [x * (p[0] - origin[0]) + y * (p[1] - origin[1]) + z * (p[2] - origin[2]) for p in tri]


def _clip(vertices, heights, *, section=False):
    """Keep a closed half-space or just its boundary. Interpolate only strict cuts."""
    result = []
    for i, h in enumerate(heights):
        g = heights[i - 1]
        if g * h < 0:
            a, b = vertices[i - 1], vertices[i]
            result.append(tuple(Fraction(g * y - h * x, g - h) for x, y in zip(a, b, strict=True)))
        if h == 0 or (not section and h > 0):
            result.append(vertices[i])
    return list(dict.fromkeys(result))


def _coplanar(a, b, normal):
    """Clip A by B's three inward edge planes, retaining zero-area contacts."""
    polygon = a
    for i, end in enumerate(b):
        start = b[i - 1]
        inward = _cross(normal, _sub(end, start))
        heights = _heights(polygon, start, inward)
        if max(heights) < 0:
            return []
        if min(heights) < 0:
            polygon = _clip(polygon, heights)
    return polygon


def _intersection(a, b):
    na, nb = _normal(a), _normal(b)
    da, db = _heights(a, b[0], nb), _heights(b, a[0], na)
    if min(da) > 0 or max(da) < 0 or min(db) > 0 or max(db) < 0:
        return None
    if not any(da):
        polygon = _coplanar(a, b, nb)
        if not polygon:
            return None
        return ("overlap" if len(polygon) >= 3 else "touch"), polygon

    # The two sections lie on one line. Order both by a nonconstant coordinate.
    direction = _cross(na, nb)
    axis = max(range(3), key=lambda k: abs(direction[k]))
    left = _clip(a, da, section=True)
    right = _clip(b, db, section=True)

    def key(p):
        return p[axis]

    lo = max(min(left, key=key), min(right, key=key), key=key)
    hi = min(max(left, key=key), max(right, key=key), key=key)
    if key(lo) > key(hi):
        return None
    if key(lo) == key(hi):
        return "touch", [lo]
    crosses = min(da) < 0 < max(da) and min(db) < 0 < max(db)
    return ("crossing" if crosses else "touch"), [lo, hi]


def contact(a, b, shared):
    """Return the contact beyond a prescribed vertex or edge of two proper triangles.

    shared contains local corners of A. For independent meshes it is empty.
    """
    a, b, scale = _lattice(a, b)
    # Two different planes can only meet along the shared line.
    if len(shared) == 2 and any(_heights(b, a[0], _normal(a))):
        return None
    result = _intersection(a, b)
    if result is None:
        return None
    kind, points = result
    if len(shared) in (1, 2) and set(points).issubset(a[i] for i in shared):
        return None
    return kind, tuple(tuple(float(x / scale) for x in p) for p in points)
