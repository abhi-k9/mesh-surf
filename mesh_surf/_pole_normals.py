"""Homogeneous normal polynomials and their variation on cubic sectors."""

from functools import lru_cache
from math import comb

import numpy as np

from ._pole import tangent_net


@lru_cache(maxsize=16)
def _product(shape_a, shape_b):
    def axis(n, m):
        i, j = np.arange(n), np.arange(m)
        k = i[:, None] + j
        f = np.array([comb(n - 1, x) for x in i], float)
        g = np.array([comb(m - 1, y) for y in j], float)
        den = np.array([comb(n + m - 2, x) for x in range(n + m - 1)], float)
        return k, np.outer(f, g) / den[k]

    h, w = np.add(shape_a, shape_b) - 1
    u, a = axis(shape_a[0], shape_b[0])
    v, b = axis(shape_a[1], shape_b[1])
    rows = u[:, None, :, None] * w + v[None, :, None, :]
    scale = a[:, None, :, None] * b[None, :, None, :]
    return rows.ravel(), scale.reshape(-1, 1), (h, w, 3)


def cross_net(x, y):
    """Tensor Bernstein coefficients of the pointwise vector cross product."""
    rows, scale, shape = _product(x.shape[:2], y.shape[:2])
    vectors = np.cross(x.reshape(-1, 1, 3), y.reshape(1, -1, 3)).reshape(-1, 3)
    return np.column_stack([np.bincount(rows, z) for z in (vectors * scale).T]).reshape(shape)


def normal_net(h):
    """Oriented Jacobian multiplied by the positive factor W to the fourth."""
    return cross_net(tangent_net(h, 0), tangent_net(h, 1))


def normal_path(h, d):
    """Initial Jacobian net and two Bernstein controls of its change."""
    u, v = tangent_net(h, 0), tangent_net(h, 1)
    a, b = tangent_net(d, 0), tangent_net(d, 1)
    linear = cross_net(a, v) + cross_net(u, b)
    return cross_net(u, v), 0.5 * linear, linear + cross_net(a, b)


def _center(h):
    """Remove a constant homogeneous translation with bounded multipliers."""
    anchor = h.reshape(-1, 4)[h[..., 3].argmax()]
    local = h.copy()
    local[..., :3] -= (h[..., 3:] / anchor[3]) * anchor[:3]
    return local


def _live(shape, corner):
    """Only discard powers known to vanish for a repeated 2 by 2 block."""
    live = np.ones(shape, bool)
    if corner is not None:
        i, j = corner
        oriented = live[:: (-1 if i else 1), :: (-1 if j else 1)]
        oriented[:3, 0] = False
        oriented[0, :3] = False
    return live


def relative_bound(h, d, corner, *, expansion=False):
    """Bound orientation on the punctured cell, including all approach paths."""
    if (
        h.shape != d.shape
        or h.ndim != 3
        or h.shape[2] != 4
        or min(h.shape[:2]) < 2
        or max(h.shape[:2]) > 6
        or (corner is not None and h.shape != (4, 4, 4))
        or not np.array_equal(h[..., 3], d[..., 3])
        or np.min(h[..., 3]) <= 0
    ):
        return None
    if corner is not None:
        i, j = corner
        for z in (h, d):
            local = z[:: (-1 if i else 1), :: (-1 if j else 1)]
            if not np.all(local[:2, :2] == local[0, 0]):
                return None
    base, local = _center(h), _center(d)
    size = max(abs(base[..., :3]).max(), abs(local[..., :3]).max())
    if not size > 0:
        return None
    scale = np.array([size, size, size, h[..., 3].max()])
    n, a, b = normal_path(base / scale, local / scale)
    live = _live(n.shape[:2], corner)
    n = n[live]
    pad = 32768 * np.finfo(float).eps
    # The displacement error includes subtraction at the original
    # scale. Propagate it through both orders of the cross product.
    err = pad * (abs(d[..., :3]).max() / size)
    amplification = 1 + abs(h[..., :3]).max() / size
    if not amplification < 1e9:
        return None
    pad *= amplification
    travel = abs(local[..., :3]).max() / size
    change_pad = err * (1 + travel + err + pad) + pad * travel
    lengths = np.hypot.reduce(n, axis=1)
    if not np.all(lengths > pad):
        return None
    axis = (n / lengths[:, None]).mean(axis=0)
    norm = np.hypot.reduce(axis)
    if not norm > 0:
        return None
    projection = n @ (axis / norm) - pad
    if not np.all(projection > 0):
        return None
    change = np.maximum(np.hypot.reduce(a[live], axis=1), np.hypot.reduce(b[live], axis=1))
    ratio = float(np.max((change + change_pad) / projection))
    if not np.isfinite(ratio):
        return None
    lower = 1 - ratio
    angle = float(np.arcsin(ratio)) if ratio < 1 else np.inf

    # Factor a uniform component out of each time ordinate. Only the
    # residual can turn the normal, even for a large area change.
    ordinates = []
    magnification = 1.0
    transverse = 0.0
    for delta in (a[live], b[live]):
        scalar = float(np.median(np.sum(n * delta, axis=1) / lengths**2))
        residual = np.hypot.reduce(delta - scalar * n, axis=1)
        r = float(np.max((residual + change_pad + pad * abs(scalar)) / projection))
        magnification = (
            max(magnification, abs(1 + scalar) + r) if np.isfinite(r + abs(scalar)) else np.inf
        )
        ordinates.append(scalar - r)
        transverse = max(transverse, r)
    # Minimize the quadratic minorant including its interior extremum.
    mid, end = ordinates
    bend = end - 2 * mid
    t = np.clip(-mid / bend, 0, 1) if bend > 0 else float(end < 0)
    aligned = 1 + t * (2 * mid + t * bend) - pad * (1 + abs(mid) + abs(end))
    if np.isfinite(aligned) and np.isfinite(transverse):
        lower = max(lower, aligned)
        if lower > 0:
            angle = min(angle, float(np.arctan2(transverse, lower)))
    if expansion:
        return lower, angle, min(1 + ratio, magnification) * (1 + pad)
    return lower, angle


def normal_hull(h, corner=None):
    """Angle bound for a rational polynomial cell, optionally with a known pole."""
    if h.shape != (4, 4, 4) or np.min(h[..., 3]) <= 0:
        return None
    # Normal direction is invariant under translation. A narrow span
    # may be far from the origin compared with its own diameter.
    local = _center(h)
    radius = abs(local[..., :3]).max()
    if not radius > 0:
        return None
    amplification = 1 + abs(h[..., :3]).max() / radius
    if not amplification < 1e9:
        return None
    net = normal_net(local / np.array([radius, radius, radius, h[..., 3].max()]))
    live = _live(net.shape[:2], corner)
    if corner is not None:
        u, v = corner
        ix = slice(None, None, -1 if u else 1), slice(None, None, -1 if v else 1)
        block = h[ix][:2, :2]
        if not np.all(block == block[0, 0]):
            return None
    return np.concatenate((net, live[..., None] * amplification), axis=2)


def normal_angle(h, axis, corner=None):
    return hull_angle(normal_hull(h, corner), axis)


def hull_angle(hull, axis):
    if hull is None:
        return np.inf
    live = hull[..., 3] > 0
    vectors = hull[live, :3]
    if not len(vectors):
        return np.inf
    slack = 32768 * np.finfo(float).eps
    pad = slack * hull[live, 3]

    def forward(n):
        axial = vectors @ n
        if not np.all(axial > pad):
            return np.inf
        lateral = np.hypot.reduce(np.cross(vectors, n), axis=1)
        angle = np.arctan2(lateral + pad, axial - pad).max() + slack
        return float(angle) if angle < np.pi / 2 else np.inf

    direct = forward(axis)
    if np.isfinite(direct):
        return direct
    # An obtuse cap is not convex. First certify a forward cap and
    # then use the spherical triangle inequality to change reference.
    center = np.mean(vectors, axis=0)
    length = np.hypot.reduce(center)
    if not length > 0:
        return np.inf
    center /= length
    aperture = forward(center)
    if not np.isfinite(aperture):
        return np.inf
    offset = np.arctan2(np.hypot.reduce(np.cross(center, axis)), center @ axis)
    return min(float(offset + aperture + slack), np.pi)
