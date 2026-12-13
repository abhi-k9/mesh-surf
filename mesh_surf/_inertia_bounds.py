"""Numerical surface inertia bounds from local covariances and the parallel-axis theorem."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from . import _centroid
from ._bounds import Bounds
from ._cell_bounds import _PAD

_I, _J = np.triu_indices(3)
_DIAG = _I == _J


@dataclass(frozen=True, eq=False)
class InertiaBounds:
    """Componentwise intervals for a symmetric thin-sheet inertia tensor."""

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


def covariance(variation):
    # Variance around the true mean is at most the mean squared
    # distance from any fixed site. Cauchy-Schwarz bounds mixed entries.
    limit = variation[:, _I] * variation[:, _J] * (1 + 8 * _PAD)
    return np.column_stack((np.where(_DIAG, 0.0, -limit), limit))


def _outer(delta):
    products = delta[:, _I] * delta[:, _J]
    products.lo[:, _DIAG] = delta.min_abs() ** 2
    return products


def _terms(values, reference):
    area = Bounds(values[:, :1], values[:, 1:2])
    offset = Bounds(values[:, 2:5], values[:, 5:8]) - reference
    return area * (Bounds(values[:, 8:14], values[:, 14:]) + _outer(offset))


def priority(values):
    q = _terms(values, 0.0)
    widths = (q.hi - q.lo).max(axis=1)
    return np.where(np.isfinite(widths), widths, np.inf)


def _tensor(q, density):
    lo, hi = np.empty((3, 3)), np.empty((3, 3))
    lo[_I, _J] = lo[_J, _I] = -q.hi
    hi[_I, _J] = hi[_J, _I] = -q.lo
    for t, x in ((lo, q.lo), (hi, q.hi)):
        a, b, c = x[_DIAG]
        np.fill_diagonal(t, np.maximum(0, [b + c, a + c, a + b]))
    return lo * density, hi * density


def _sum(values, reference, density):
    if reference is None:
        c = _centroid.summarize(np.zeros(3), values[:, :8], 0, None)
        reference = 0.5 * c.lower + 0.5 * c.upper
        offset = Bounds(c.lower[None] - reference, c.upper[None] - reference)
        correction = Bounds(fsum(values[:, 0]), fsum(values[:, 1])) * _outer(offset)[0]
    else:
        correction = 0.0
    terms = _terms(values, reference)
    pad = _PAD * np.array(list(map(fsum, terms.max_abs().T)))
    lower = np.array(list(map(fsum, terms.lo.T))) - pad
    upper = np.array(list(map(fsum, terms.hi.T))) + pad
    return _tensor(Bounds(lower, upper) - correction, density)


def summarize(origin, about, density, values, checked, previous):
    lo, hi = np.full((3, 3), -np.inf), np.full((3, 3), np.inf)
    if np.isfinite(values).all() and (values[:, 0] > 0).any():
        try:
            a, b = _sum(values, None if about is None else about - origin, density)
            if np.isfinite(a).all() and np.isfinite(b).all():
                lo, hi = np.nextafter(a, -np.inf), np.nextafter(b, np.inf)
        except (ValueError, OverflowError):
            # A signed sum can overflow even when later cancellation
            # would be finite. Do not report a finite bound in this case.
            pass
    if previous is not None:
        lo, hi = np.maximum(lo, previous.lower), np.minimum(hi, previous.upper)
    if np.any(lo > hi):
        raise ArithmeticError("inconsistent numerical inertia bounds")
    lo.setflags(write=False)
    hi.setflags(write=False)
    return InertiaBounds(
        lo, hi, checked, None if np.isfinite(hi - lo).all() else "unresolved_moments"
    )
