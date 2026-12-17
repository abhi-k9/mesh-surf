"""Homogeneous normal polynomials and their variation on cubic sectors."""

import numpy as np

from ._pole import tangent_net
from ._pole_product import cross_net
from ._pole_stretch import stretch_bounds


def normal_net(h):
    """Oriented Jacobian multiplied by the positive factor W to the fourth."""
    return cross_net(tangent_net(h, 0), tangent_net(h, 1))


def normal_path(h, d):
    """Initial Jacobian net and two Bernstein controls of its change."""
    return _normal_path(*_tangents(h, d))


def _tangents(h, d):
    return tangent_net(h, 0), tangent_net(h, 1), tangent_net(d, 0), tangent_net(d, 1)


def _normal_path(u, v, a, b):
    linear = cross_net(a, v) + cross_net(u, b)
    return cross_net(u, v), 0.5 * linear, linear + cross_net(a, b)


def _center(h):
    """Remove a constant homogeneous translation with bounded multipliers."""
    anchor = h.reshape(-1, 4)[h[..., 3].argmax()]
    local = h.copy()
    local[..., :3] -= (h[..., 3:] / anchor[3]) * anchor[:3]
    return local


def _collapsed(h, corner):
    i, j = corner
    z = h[:: 1 - 2 * i, :: 1 - 2 * j]
    return np.all(z[:2, :2] == z[0, 0])


def _live(shape, corner):
    """Only discard powers known to vanish for a repeated 2 by 2 block."""
    live = np.ones(shape, bool)
    if corner is not None:
        i, j = corner
        oriented = live[:: (-1 if i else 1), :: (-1 if j else 1)]
        oriented[:3, 0] = False
        oriented[0, :3] = False
    return live


def relative_bound(h, d, corner, *, expansion=False, stretch=False, aspect=False):
    """Bound orientation on the punctured cell, including all approach paths."""
    if (
        h.shape != d.shape
        or h.ndim != 3
        or h.shape[2] != 4
        or not np.isfinite(h).all()
        or not np.isfinite(d).all()
        or min(h.shape[:2]) < 2
        or max(h.shape[:2]) > 6
        or (corner is not None and h.shape != (4, 4, 4))
        or not np.array_equal(h[..., 3], d[..., 3])
        or np.min(h[..., 3]) <= 0
    ):
        return None
    if corner is not None and not all(_collapsed(z, corner) for z in (h, d)):
        return None
    base, local = _center(h), _center(d)
    size = max(abs(base[..., :3]).max(), abs(local[..., :3]).max())
    if not size > 0:
        return None
    scale = np.array([size, size, size, h[..., 3].max()])
    tangents = _tangents(base / scale, local / scale)
    n, a, b = _normal_path(*tangents)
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
    result = (lower, angle)
    if expansion:
        result += (min(1 + ratio, magnification) * (1 + pad),)
    if stretch:
        # Nine entries share the same tangent products as the linear
        # normal term. Pad the matrix norm as well as the denominator.
        values = stretch_bounds(tangents, live, projection, 3 * change_pad, n, pad)
        result += values if aspect else values[:2]
    return result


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
    if corner is not None and not _collapsed(h, corner):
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
