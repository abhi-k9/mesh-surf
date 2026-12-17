"""Scale-free evaluation of cubic corner directions."""

import numpy as np

from ._bezier import bernstein


def _fractions(x, y):
    """Relative contributions of x and y² at a nonzero corner offset."""
    root = np.sqrt(x)
    scale = np.maximum(root, y)
    a, b = (root / scale) ** 2, (y / scale) ** 2
    return a / (a + b), b / (a + b)


def _partial(net, x, y):
    """Evaluate a 2 by 3 degree derivative net divided by x+y².

    The collapsed block makes the first two coefficients of the
    first row identically zero. All other rows contain a factor x.
    """
    a, b = _fractions(x, y)
    rows = (2 * (1 - x)[:, None], x[:, None])
    weights = bernstein(y, 3)
    along = rows[0] * (weights @ net[1]) + rows[1] * (weights @ net[2])
    across = (1 - x)[:, None] ** 2 * (3 * (1 - y)[:, None] * net[0, 2] + y[:, None] * net[0, 3])
    return a[:, None] * along + b[:, None] * across


def _core(details, key, corner, u, v):
    """Exclude windows whose derivative could enter the factored expression."""
    mask = np.ones(len(u), bool)
    for detail in details:
        window = detail.windows[key]
        if detail.lr is not None or max(window.distances(*corner)) > 1:
            continue
        if window.anchor != corner or window.sharp_axis is not None:
            return np.zeros_like(mask)
        a, b = window.distances(u, v)
        mask &= np.maximum(a, b) < 4.0 ** (-len(detail.handles))
    return mask


# Below this radius a squared offset can approach the underflow range.
SMALL_RADIUS = 1.0e-140


def offsets(key, corner, details, x, y):
    """Select sites where the base polynomial supplies both tangent directions."""
    i, j = corner
    s, t = 2 * abs(x - i), 2 * abs(y - j)
    radius = np.maximum(s, t)
    ids = np.flatnonzero((radius > 0) & (radius < SMALL_RADIUS))
    if len(ids) and details:
        ids = ids[_core(details, key, corner, x[ids], y[ids])]
    return ids, s[ids], t[ids]


def directions(nets, corner, s, t):
    """Factor either homogeneous derivatives or basis columns in the same chart."""
    i, j = corner
    for axis, (z, a, b) in enumerate(((nets[1, 0], s, t), (nets[0, 1], t, s))):
        oriented = z[:: 1 - 2 * i, :: 1 - 2 * j].swapaxes(0, axis)
        yield _partial(oriented, a, b)


def rescale(net, h, key, corner, details, x, y, du, dv):
    """Recover both directions at off-pole sites in the underflow range."""
    ids, s, t = offsets(key, corner, details, x, y)
    if not len(ids):
        return
    weight = h[ids, 3:]
    point = h[ids, :3] / weight
    for out, value in zip((du, dv), directions(net, corner, s, t), strict=True):
        out[ids] = (value[:, :3] - point * value[:, 3:]) / weight
