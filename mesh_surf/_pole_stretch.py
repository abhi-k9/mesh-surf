"""Coefficient bounds for a moving rational tangent plane near a pole."""

import numpy as np

from ._affine_path import affine_path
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
    if not np.all(projection > 0) or not np.isfinite(matrices).all() or not np.isfinite(error):
        return np.inf
    lengths = np.hypot.reduce(matrices.reshape(-1, 9), axis=1)
    try:
        spectral = np.linalg.svd(matrices, compute_uv=False)[:, 0]
        lengths = np.fmin(lengths, spectral * (1 + 128 * np.finfo(float).eps))
    except np.linalg.LinAlgError:
        # The Frobenius norm remains an upper bound if SVD did not converge.
        pass
    return float(np.max((lengths + error) / projection))


def stretch_bounds(tangents, live, projection, error, n, pad):
    """Enclose all singular values of I + tD on the starting tangent plane."""
    matrices = transport(*tangents)[live]
    r = radius(matrices, projection, error)
    low, high = max(0.0, 1 - r), 1 + r
    if not np.isfinite(r) or r == 0:
        return low, high, 1.0 if r == 0 else np.inf
    ratio = np.inf
    base = skew(n)
    scale = dilation(matrices, base)
    e = radius(matrices - scale * base, projection, error + pad * abs(scale))
    if np.isfinite(e):
        # Reverse triangle inequality while 1+t*scale remains positive.
        low = max(low, min(1.0, 1 + scale - e) - pad)
        high = min(high, max(1.0, abs(1 + scale) + e) + pad)
        if 1 + scale > e + pad:
            # The relative perturbation t e / (1+t scale) increases
            # monotonically up to the endpoint.
            ratio = (1 + scale + e + pad) / (1 + scale - e - pad)
    L = affine(matrices, base, projection, scale)
    if L is not None:
        margin = error + pad * np.linalg.norm(L)
        delta = radius(matrices - L @ base, projection, margin)
        a, b, k = affine_path(L, delta, pad, aspect=True)
        ratio = min(ratio, k)
        low, high = max(low, a), min(high, b)
    return low, high, ratio


def skew(n):
    """Return u vᵀ − v uᵀ given n = u × v, coefficient by coefficient."""
    x, y, z = n.T
    zero = np.zeros_like(x)
    return np.stack((zero, z, -y, -z, zero, x, y, -x, zero), axis=1).reshape(-1, 3, 3)


def dilation(matrices, base):
    """Represent a shared scale separately from nonuniform motion."""
    weights = np.sum(base * base, axis=(1, 2))
    return float(np.median(np.sum(matrices * base, axis=(1, 2)) / weights))


def affine(matrices, base, projection, scale):
    """Choose L by least squares. The residual is bounded separately."""

    # Fit L B_i ≈ T_i. Reference the scalar model in directions not
    # identified by a planar cell. Normalize rows by the cone denominator.
    def rows(m):
        return (m.swapaxes(-1, -2) / projection[:, None, None]).reshape(-1, 3)

    prior = np.eye(3) * scale
    residual = matrices - scale * base
    try:
        fit, _, rank, _ = np.linalg.lstsq(rows(base), rows(residual), rcond=1.0e-8)
    except np.linalg.LinAlgError:
        return None
    result = prior + fit.T
    if rank == 2:
        result = _complete(result, base)
    return result if np.isfinite(result).all() else None


def _complete(L, base):
    """Choose an oriented image normal for a planar endpoint.

    This is only a candidate extension. We always re-evaluate its residual
    on every coefficient, including deviations from planarity.
    """
    # A nonzero row pair of this skew matrix spans the starting plane.
    B = base[np.argmax(np.sum(base * base, axis=(1, 2)))]
    normal = np.array([B[1, 2], B[2, 0], B[0, 1]])
    normal /= np.linalg.norm(normal)
    x = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    x /= np.linalg.norm(x)
    y = np.cross(normal, x)
    F = np.eye(3) + L
    image = np.cross(F @ x, F @ y)
    size = np.linalg.norm(image)
    if not size > 0 or not np.isfinite(size):
        return L
    # Choose the geometric mean stretch so similarities remain similarities.
    return L + np.outer(image / np.sqrt(size) - F @ normal, normal)
