"""Coefficient bounds for a moving rational tangent plane near a pole."""

import numpy as np

from ._pole_product import _product


def transport(u, v, a, b):
    """Net of a vᵀ − b uᵀ on the same degree grid as u × v."""
    rows, factors, shape = _product(u.shape[:2], v.shape[:2])
    u, a = (z.reshape(-1, 1, 3, 1) for z in (u, a))
    v, b = (z.reshape(1, -1, 1, 3) for z in (v, b))
    values = (a * v - (u * b).swapaxes(-1, -2)).reshape(-1, 9)
    return np.column_stack([np.bincount(rows, w) for w in (values * factors).T]).reshape(*shape, 3)


def radius(matrices, projection, error):
    """Bound ||T||₂ / |N| by the worst projected coefficient quotient."""
    if not np.all(projection > 0) or not np.isfinite(matrices).all():
        return np.inf
    lengths = np.hypot.reduce(matrices.reshape(-1, 9), axis=1)
    try:
        spectral = np.linalg.svd(matrices, compute_uv=False)[:, 0]
        lengths = np.fmin(lengths, spectral * (1 + 128 * np.finfo(float).eps))
    except np.linalg.LinAlgError:
        # The Frobenius norm remains an upper bound if SVD did not converge.
        pass
    return float(np.max((lengths + error) / projection))


def stretch_bounds(tangents, live, projection, error):
    """Enclose all singular values of I + tD on the starting tangent plane."""
    matrices = transport(*tangents)[live]
    r = radius(matrices, projection, error)
    return max(0.0, 1 - r), 1 + r


def skew(n):
    """Return u vᵀ − v uᵀ given n = u × v, coefficient by coefficient."""
    x, y, z = n.T
    zero = np.zeros_like(x)
    return np.stack((zero, z, -y, -z, zero, x, y, -x, zero), axis=1).reshape(-1, 3, 3)


def dilation(matrices, base):
    """Represent a shared scale separately from nonuniform motion."""
    weights = np.sum(base * base, axis=(1, 2))
    return float(np.median(np.sum(matrices * base, axis=(1, 2)) / weights))
