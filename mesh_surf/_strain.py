"""Local length and area changes under fixed-weight surface motion."""

from typing import NamedTuple

import numpy as np

from ._motion import _fraction, displacement, orientation_vectors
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


class SurfaceDeformation(NamedTuple):
    """Tangential map in model coordinates and its two principal stretches."""

    gradient: np.ndarray
    initial_normal: np.ndarray
    min_stretch: np.ndarray
    max_stretch: np.ndarray

    @property
    def area_ratio(self):
        """Unsigned Jacobian ratio, independent of the chart parametrization."""
        with np.errstate(over="ignore"):
            return self.min_stretch * self.max_stretch

    @property
    def anisotropy(self):
        """Ratio of largest to smallest stretch, infinite on collapse."""
        with np.errstate(all="ignore"):
            return np.where(self.min_stretch > 0, self.max_stretch / self.min_stretch, np.inf)

    def stretch(self, direction):
        """Project a model-space direction into the starting plane and measure stretch."""
        if np.iscomplexobj(direction):
            raise ValueError("expected real directions")
        d = np.asarray(direction, dtype=float)
        if d.shape[-1:] != (3,) or not np.isfinite(d).all():
            raise ValueError("expected finite XYZ directions")
        n = self.initial_normal
        size = abs(d).max(axis=-1, keepdims=True)
        d = d / np.where(size > 0, size, 1)
        tangent = d - np.sum(d * n, axis=-1, keepdims=True) * n
        length = np.hypot.reduce(tangent, axis=-1, keepdims=True)
        if not (length > 128 * np.finfo(float).eps).all():
            raise ValueError("direction has no resolved tangent component")
        vector = (self.gradient @ (tangent / length)[..., None])[..., 0]
        return np.hypot.reduce(vector, axis=-1)

    @property
    def green_strain(self):
        """Green-Lagrange strain, extended by zero on the starting normal."""
        n = self.initial_normal
        with np.errstate(over="ignore", invalid="ignore"):
            gram = self.gradient.swapaxes(-1, -2) @ self.gradient
            result = 0.5 * (gram - np.eye(3) + n[..., :, None] * n[..., None, :])
        if not np.isfinite(result).all():
            raise ValueError("strain exceeds floating-point range")
        return result


def _deformation(D, n):
    # The starting unit normal is annihilated. The two leading singular
    # values are independent of the chart speed and of the UV shear.
    F = np.eye(3) - n[..., :, None] * n[..., None, :] + D
    if F.size <= 9 * 4096:
        values = np.linalg.svd(F, compute_uv=False)
    else:
        flat = F.reshape(-1, 3, 3)
        values = np.empty((len(flat), 3))
        for start in range(0, len(flat), 4096):
            block = slice(start, start + 4096)
            values[block] = np.linalg.svd(flat[block], compute_uv=False)
        values = values.reshape(F.shape[:-1])
    if not np.isfinite(values).all():
        raise ValueError("stretch exceeds floating-point range")
    return SurfaceDeformation(F, n, values[..., 1], values[..., 0])


def deformation(move, args, side, allow_poles, fraction):
    t = _fraction(fraction)
    delta = displacement(move)
    u, v = orientation_vectors(move._owner, args, side, allow_poles)
    a, b = orientation_vectors(delta, args, side, allow_poles)
    return _deformation(*_gradient(u, v, t * a, t * b))
