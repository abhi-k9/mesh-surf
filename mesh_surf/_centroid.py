"""First moments of the spline image, relative to its working origin."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD
from ._centered import mean_site
from ._covariance import covariance


@dataclass(frozen=True, eq=False)
class CentroidBounds:
    """Component intervals of the area centroid in model coordinates."""

    lower: np.ndarray
    upper: np.ndarray
    elements_checked: int
    reason: str | None = None

    @property
    def width(self):
        return float(np.max(self.upper - self.lower))

    def error_interval(self, point):
        """Lower and upper Euclidean distances to a candidate centroid."""
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("point must be a finite XYZ vector")
        with np.errstate(all="ignore"):
            delta = Bounds(self.lower - point, self.upper - point)
            low = np.hypot.reduce(delta.min_abs())
            high = np.hypot.reduce(delta.max_abs())
            return float(np.nextafter(low * (1 - _PAD), 0)), float(
                np.nextafter(high * (1 + _PAD), np.inf)
            )

    @property
    def converged(self):
        return self.reason is None


class PositionRange:
    """Accumulate tangent ranges across all cells touched by a UV element."""

    def __init__(self, n):
        self.lo = np.full((n, 2, 3), np.inf)
        self.hi = -self.lo
        self.minimum = np.full(n, np.inf)
        self.maximum = np.zeros(n)

    def add(self, rows, u, v, a, b):
        np.minimum.at(self.minimum, rows, a)
        np.maximum.at(self.maximum, rows, b)
        np.minimum.at(self.lo, rows, np.stack((u.lo, v.lo), axis=1))
        np.maximum.at(self.hi, rows, np.stack((u.hi, v.hi), axis=1))

    def enclose(self, surface, key, low, high, area, tri, order):
        sites, shift = mean_site(low, high, tri)
        args = () if key == -1 else (int(key),)
        p = surface._evaluate(*args, *sites.T, "++", 0, local=True)[0]
        delta = np.maximum(sites - low, high - sites)
        speed = Bounds(self.lo, self.hi).max_abs()
        variation = (speed * delta[:, :, None]).sum(axis=1)
        # Split J into its lower bound plus a nonnegative remainder.
        # The constant part enjoys the same cancellation as the area.
        mean = ((self.hi - self.lo) * (high - low)[:, :, None] / 8 + speed * shift[:, :, None]).sum(
            axis=1
        )
        deviation = (speed * ((high - low) / 4 + shift)[:, :, None]).sum(axis=1)
        a, b = self.minimum[:, None], self.maximum[:, None]
        first = (a / area[:, :1]) * mean + ((b - a) / area[:, :1]) * deviation
        radius = np.where((first >= 0) & (first < variation), first, variation) + 8 * _PAD * (
            abs(p) + variation
        )
        radius = np.where(np.isfinite(radius), radius, np.inf)
        result = np.column_stack((area, p - radius, p + radius))
        if order == 2:
            cov = covariance(self, area, variation, radius, low, high, sites, shift, tri)
            result = np.column_stack((result, cov))
        return result


def priority(values):
    spread = (values[:, 5:] - values[:, 2:5]).max(axis=1)
    size = np.abs(values[:, 2:]).max(axis=1)
    cost = values[:, 1] * spread + (values[:, 1] - values[:, 0]) * size
    return np.where(np.isfinite(cost), cost, np.inf)


def _minimum_mean(x, a, b):
    """Bound the smallest weighted mean with independently uncertain weights."""
    # At a trial center t, minimize sum(w * (x-t)) by selecting the
    # larger weight to its left. Newton updates solve that piecewise
    # linear residual. A final residual bound works even before convergence.
    total = fsum(b)
    minimum = fsum(a)
    t = fsum(b * x) / total
    for _ in range(4):
        w = np.where(x < t, b, a)
        next_t = fsum(w * x) / fsum(w)
        if t == next_t:
            break
        t = next_t
    delta = x - t
    w = np.where(delta < 0, b, a)
    residual = fsum(w * delta) - _PAD * fsum(w * (abs(x) + abs(t)))
    return max(x.min(), t + residual / (total if residual >= 0 else minimum) - _PAD * abs(t))


def summarize(origin, values, checked, previous):
    # Normalize positions and weights before forming any products.
    a, b = values[:, 0], values[:, 1]
    if not np.isfinite(values).all() or not np.any(a > 0):
        lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    else:
        scale = b.max()
        a, b = a / scale, b / scale
        size = np.abs(values[:, 2:]).max(axis=0)
        coords = values[:, 2:] / np.where(size > 0, size, 1)
        if fsum(a) == 0:
            lo, hi = coords[:, :3].min(axis=0), coords[:, 3:].max(axis=0)
        else:
            lo = [_minimum_mean(x, a, b) for x in coords[:, :3].T]
            hi = [-_minimum_mean(-x, a, b) for x in coords[:, 3:].T]
        lo, hi = origin + lo * size[:3], origin + hi * size[3:]
        lo, hi = np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)
    if previous is not None:
        lo, hi = np.maximum(lo, previous.lower), np.minimum(hi, previous.upper)
    if (lo > hi).any():
        raise ArithmeticError("inconsistent numerical centroid bounds")
    lo.setflags(write=False)
    hi.setflags(write=False)
    return CentroidBounds(
        lo, hi, checked, None if np.isfinite(hi - lo).all() else "unresolved_area"
    )
