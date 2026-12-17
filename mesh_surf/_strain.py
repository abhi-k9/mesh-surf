"""Local length and area changes under fixed-weight surface motion."""

import numpy as np

from ._patch import unit_normal


def _gradient(u, v, a, b):
    """Recover the tangential map D satisfying Du=a, Dv=b and Dn=0."""
    n = unit_normal(u, v)
    x, y = (abs(z).max(axis=-1, keepdims=True) for z in (u, v))
    with np.errstate(all="ignore"):
        u, v, a, b = u / x, v / y, a / x, b / y
        det = np.hypot.reduce(np.cross(u, v), axis=-1, keepdims=True)
        dual_u, dual_v = np.cross(v, n) / det, np.cross(n, u) / det
        D = a[..., :, None] * dual_u[..., None, :] + b[..., :, None] * dual_v[..., None, :]
    if not np.isfinite(D).all():
        raise ValueError("displacement gradient exceeds floating-point range")
    return D, n
