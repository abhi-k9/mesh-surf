"""First moments of the spline image, relative to its working origin."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD
from ._centered import mean_site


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

    def enclose(self, surface, key, low, high, area, tri):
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
        return np.column_stack((area, p - radius, p + radius))


def priority(values):
    spread = (values[:, 5:] - values[:, 2:5]).max(axis=1)
    size = np.abs(values[:, 2:]).max(axis=1)
    cost = values[:, 1] * spread + (values[:, 1] - values[:, 0]) * size
    return np.where(np.isfinite(cost), cost, np.inf)


def summarize(origin, values, checked, previous):
    area = Bounds(values[:, :1], values[:, 1:2])
    den = Bounds(fsum(area.lo[:, 0]), fsum(area.hi[:, 0]))
    if den.lo <= 0 or not np.isfinite(values).all():
        lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    else:
        bounds = Bounds(values[:, 2:5], values[:, 5:])
        moment = bounds * (area / den)
        pad = _PAD * bounds.max_abs().max(axis=0)
        lo = origin + np.maximum(
            bounds.lo.min(axis=0), np.array(list(map(fsum, moment.lo.T))) - pad
        )
        hi = origin + np.minimum(
            bounds.hi.max(axis=0), np.array(list(map(fsum, moment.hi.T))) + pad
        )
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
