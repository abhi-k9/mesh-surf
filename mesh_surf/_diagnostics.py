"""Local differential diagnostics. A singular sample must not hide its neighbors."""

from dataclasses import dataclass

import numpy as np

from ._bezier import Derivatives
from ._curvature import principal_curvatures
from ._patch import normal_field

_TOL = 128 * np.finfo(float).eps


@dataclass(frozen=True)
class SurfaceDiagnostics:
    """One entry per input site, with vectors or ordered pairs on the last axis.

    The focal interval is open and contains zero. Both offset factors
    must stay positive along the path from zero to the requested distance.
    Undefined normals and curvature data are NaN. Alignment is the cosine
    with the supplied reference direction, or None without a reference.
    """

    normal: np.ndarray
    area: np.ndarray
    condition_ratio: np.ndarray
    regular: np.ndarray
    alignment: np.ndarray | None
    principal_curvatures: np.ndarray
    focal_interval: np.ndarray
    offset_factors: np.ndarray

    @property
    def offset_singular(self):
        """A principal factor vanishes at the requested offset, to roundoff."""
        return np.any(np.abs(self.offset_factors) <= _TOL, axis=-1)

    @property
    def offset_at_risk(self):
        """The path reaches a focal distance or has unavailable curvature."""
        return ~np.all(self.offset_factors > _TOL, axis=-1)


def parameters(offset, reference_normal, shape=()):
    if np.ndim(offset):
        raise ValueError("offset must be a finite signed distance")
    distance = float(offset)
    if not np.isfinite(distance):
        raise ValueError("offset must be a finite signed distance")
    direction = None
    if reference_normal is not None:
        n = np.asarray(reference_normal, dtype=float)
        if n.shape[-1:] != (3,) or not np.all(np.isfinite(n)):
            raise ValueError("expected finite reference normals with last dimension 3")
        scale = np.max(np.abs(n), axis=-1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("reference normals must be nonzero")
        n = n / scale
        direction = np.broadcast_to(n / np.linalg.norm(n, axis=-1, keepdims=True), shape + (3,))
    return distance, direction


def diagnostics(jet, offset, reference_normal):
    """Use a scaled Gram matrix and the usual curvature sign convention."""
    shape = jet.du.shape[:-1]
    distance, reference = parameters(offset, reference_normal, shape)
    normal, regular = normal_field(jet.du, jet.dv)
    alignment = None if reference is None else np.sum(normal * reference, axis=-1)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # |du x dv| divided by sigma_max^2 equals sigma_min / sigma_max.
        # Scale separately for area, then by a common speed for the ratio.
        a, b = (np.hypot.reduce(x, axis=-1) for x in (jet.du, jet.dv))
        u, v = jet.du / a[..., None], jet.dv / b[..., None]
        sine = np.hypot.reduce(np.cross(u, v), axis=-1)
        cosine = (u * v).sum(axis=-1)
        area = np.where((a == 0) | (b == 0), 0.0, np.minimum(a, b) * (np.maximum(a, b) * sine))
        r = np.minimum(a, b) / np.maximum(a, b)
        trace = 1 + r * r
        gap = np.hypot(1 - r * r, 2 * r * cosine)
        ratio = np.where(regular, 2 * r * sine / (trace + gap), 0.0)

        k = np.full(shape + (2,), np.nan)
        valid = regular.copy()
        for field in jet[3:]:
            valid = valid & np.isfinite(field).all(axis=-1)
        if np.any(valid):
            k[valid] = principal_curvatures(Derivatives(*(x[valid] for x in jet)))
        lower = np.where(k[..., 0] < 0, 1 / k[..., 0], -np.inf)
        upper = np.where(k[..., 1] > 0, 1 / k[..., 1], np.inf)
        available = np.isfinite(k).all(axis=-1, keepdims=True)
        interval = np.where(available, np.stack((lower, upper), axis=-1), np.nan)
        factors = np.where(available, 1 - distance * k, np.nan)

    return SurfaceDiagnostics(normal, area, ratio, regular, alignment, k, interval, factors)
