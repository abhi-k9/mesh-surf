"""Integer coordinates for exact predicates on finite binary64 positions."""


def lattice(points):
    """Return integer triples and the common power-of-two denominator."""
    ratios = [x.as_integer_ratio() for p in points for x in p]
    scale = max(d for _, d in ratios)
    coords = (n * (scale // d) for n, d in ratios)
    return list(zip(coords, coords, coords, strict=True)), scale


def subtract(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def normal(tri):
    a, b, c = tri
    return cross(subtract(b, a), subtract(c, a))
