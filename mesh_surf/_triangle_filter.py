"""Conservative floating-point exclusions before exact triangle clipping."""

import numpy as np

# A difference of two projected points has six products, each using
# translated coordinates, and two short sums. Use 64 eps times the largest
# possible product as a guard, with an absolute floor for underflow.
_EPS = 64 * np.finfo(float).eps
_FLOOR = 64 * np.finfo(float).tiny


def _dot(p, axis):
    return np.einsum("ijk,ik->ij", p, axis)


def _gap(a, b, axis, scale):
    """Any computed axis is a valid candidate. Bound only its projection error."""
    margin = scale * abs(axis).max(axis=1) * _EPS + _FLOOR
    x, y = _dot(a, axis), _dot(b, axis)
    gap = np.maximum(x.min(axis=1) - y.max(axis=1), y.min(axis=1) - x.max(axis=1))
    return np.isfinite(gap) & (gap > margin)


def _separate(a, b):
    """Try the two face normals and in-plane edge normals for disjoint IDs."""
    b = b - a[:, :1]
    a = a - a[:, :1]
    scale = np.maximum(abs(a).max(axis=(1, 2)), abs(b).max(axis=(1, 2)))
    clear = _gap(a, b, b.sum(axis=1) - a.sum(axis=1), scale)
    for side in (0, 1):
        rows = np.flatnonzero(~clear)
        if not len(rows):
            break
        x, y, size = a[rows], b[rows], scale[rows]
        tri = (x, y)[side]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        separated = _gap(x, y, normal, size)
        for i in range(3):
            axis = np.cross(normal, tri[:, i] - tri[:, i - 1])
            separated |= _gap(x, y, axis, size)
        clear[rows] = separated
    return clear


def _apart_at_vertex(a, b):
    """Try a plane through the common origin separating both pairs of rays."""
    rays = np.concatenate((a, b), axis=1)
    lengths = np.sqrt(np.einsum("ijk,ijk->ij", rays, rays))
    unit = rays / lengths[:, :, None]
    # Closest pair of rays suggests an angular bisector. Even a poor choice
    # is safe because we check strict separation of all four original rays.
    angles = np.einsum("ijk,ilk->ijl", unit[:, :2], unit[:, 2:])
    i, j = divmod(angles.reshape(-1, 4).argmax(axis=1), 2)
    rows = np.arange(len(i))
    axis = unit[rows, i] - unit[rows, j + 2]
    values = _dot(rays, axis)
    margin = abs(rays).max(axis=2) * abs(axis).max(axis=1)[:, None] * _EPS + _FLOOR
    positive = (values[:, :2] > margin[:, :2]).all(axis=1)
    negative = (values[:, 2:] < -margin[:, 2:]).all(axis=1)
    return positive & negative & np.isfinite(values).all(axis=1)


def _apart_at_edge(edge, a, b):
    """In any coordinate projection, opposite strict sides imply a clean edge."""
    factor = abs(edge).max(axis=1)
    ma = factor * abs(a).max(axis=1) * _EPS + _FLOOR
    mb = factor * abs(b).max(axis=1) * _EPS + _FLOOR
    x, y = np.cross(edge, a), np.cross(edge, b)
    opposite = ((x > ma[:, None]) & (y < -mb[:, None])) | ((x < -ma[:, None]) & (y > mb[:, None]))
    return (opposite & np.isfinite(x) & np.isfinite(y)).any(axis=1)


def remaining(first, second, x, y):
    """Return candidate offsets that still need exact intersection tests."""
    ia, ib = first.triangles[x], second.triangles[y]
    a, b = first.vertices[ia], second.vertices[ib]
    if first is second:
        equal = ia[:, :, None] == ib[:, None, :]
        left, right = equal.any(axis=2), equal.any(axis=1)
        shared = left.sum(axis=1)
    else:
        shared = np.zeros(len(x), dtype=np.intp)
    keep = np.ones(len(x), dtype=bool)
    # Extreme magnitudes can overflow a proposed axis. Nonfinite comparisons
    # cannot prove separation and fall through to integer arithmetic.
    with np.errstate(all="ignore"):
        r = np.flatnonzero(shared == 2)
        if len(r):
            u, v = a[r][left[r]].reshape(-1, 2, 3).transpose(1, 0, 2)
            keep[r] = ~_apart_at_edge(v - u, a[r][~left[r]] - u, b[r][~right[r]] - u)
        r = np.flatnonzero(shared == 1)
        if len(r):
            origin = a[r][left[r]][:, None]
            keep[r] = ~_apart_at_vertex(
                a[r][~left[r]].reshape(-1, 2, 3) - origin,
                b[r][~right[r]].reshape(-1, 2, 3) - origin,
            )
        r = np.flatnonzero(shared == 0)
        if len(r):
            keep[r] = ~_separate(a[r], b[r])
    return np.flatnonzero(keep)
