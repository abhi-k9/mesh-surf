"""Numerical surface inertia bounds from local covariances and the parallel-axis theorem."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from . import _centroid
from ._bounds import Bounds
from ._cell_bounds import _PAD
from ._covariance import _DIAG, _I, _J
from ._scalar import ScalarBounds


@dataclass(frozen=True, eq=False)
class PrincipalBounds:
    """Ordered moment enclosures and separation flags for the chosen reference."""

    lower: np.ndarray
    upper: np.ndarray
    isolated: np.ndarray
    elements_checked: int
    reason: str | None = None

    @property
    def width(self):
        return float(np.max(self.upper - self.lower))

    @property
    def converged(self):
        return self.reason is None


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

    def principal(self):
        """Enclose ordered eigenvalues without choosing individual axes."""
        scale = max(abs(self.lower).max(), abs(self.upper).max())
        lo, hi = np.zeros(3), np.full(3, np.inf)
        if np.isfinite(scale):
            with np.errstate(all="ignore"):
                unit = scale if scale > 0 else 1.0
                a, b = self.lower / unit, self.upper / unit
                center = 0.5 * a + 0.5 * b
                # For symmetric E with |E| <= R, both diag(R 1) +/- E
                # are diagonally dominant and positive semidefinite.
                pad = np.diag((0.5 * (b - a)).sum(axis=1) + 8 * _PAD)
                lower = np.linalg.eigvalsh(center - pad)
                upper = np.linalg.eigvalsh(center + pad)
                lo = np.maximum(0.0, np.nextafter(lower * unit, 0.0))
                hi = np.nextafter(upper * unit, np.inf)
        gaps = hi[:-1] < lo[1:]
        isolated = np.array([gaps[0], gaps.all(), gaps[1]])
        for x in (lo, hi, isolated):
            x.setflags(write=False)
        return PrincipalBounds(lo, hi, isolated, self.elements_checked, self.reason)

    def axis_moment(self, direction):
        """Bound the moment about a line through the integration reference."""
        if np.iscomplexobj(direction):
            raise ValueError("direction must be real")
        d = np.asarray(direction, dtype=float)
        if d.shape != (3,) or not np.isfinite(d).all() or not d.any():
            raise ValueError("direction must be a nonzero finite XYZ vector")
        with np.errstate(all="ignore"):
            d = d / max(abs(d))
            coefficients = np.outer(d, d) / (d @ d)
            scale = max(abs(self.lower).max(), abs(self.upper).max())
            if not np.isfinite(scale):
                return ScalarBounds(
                    0.0, np.inf, self.elements_checked, self.reason or "unresolved_moments"
                )
            if scale == 0:
                return ScalarBounds(0.0, 0.0, self.elements_checked, self.reason)
            terms = Bounds(self.lower / scale, self.upper / scale) * coefficients
            # Keep the full symmetric product including both mixed entries.
            lo = max(0.0, float(np.nextafter((terms.lo.sum() - 8 * _PAD) * scale, 0.0)))
            hi = float(np.nextafter((terms.hi.sum() + 8 * _PAD) * scale, np.inf))
        return ScalarBounds(lo, hi, self.elements_checked, self.reason)

    def error_interval(self, tensor):
        """Bound Frobenius distance to a tensor in the same axes and units."""
        if np.iscomplexobj(tensor):
            raise ValueError("tensor must be real")
        tensor = np.asarray(tensor, dtype=float)
        if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
            raise ValueError("tensor must be a finite 3x3 matrix")
        with np.errstate(all="ignore"):
            delta = Bounds(self.lower - tensor, self.upper - tensor)
            low = np.hypot.reduce(delta.min_abs().ravel())
            high = np.hypot.reduce(delta.max_abs().ravel())
            return float(np.nextafter(low * (1 - _PAD), 0.0)), float(
                np.nextafter(high * (1 + _PAD), np.inf)
            )

    @property
    def converged(self):
        return self.reason is None


def _outer(delta):
    products = delta[:, _I] * delta[:, _J]
    products.lo[:, _DIAG] = delta.min_abs() ** 2
    return products


def _terms(values, reference):
    area = Bounds(values[:, :1], values[:, 1:2])
    offset = Bounds(values[:, 2:5], values[:, 5:8]) - reference
    return area * (Bounds(values[:, 8:14], values[:, 14:]) + _outer(offset))


def _normalized(values, reference):
    # Normalize area and length independently before any outer products.
    # The last twelve columns store covariance, in squared length units.
    area = int(np.frexp(values[:, 1].max())[1])
    radius = max(np.abs(values[:, 2:8]).max(), np.sqrt(np.abs(values[:, 8:]).max()))
    if reference is not None:
        radius = max(radius, np.abs(reference).max())
    length = int(np.frexp(radius)[1])
    shifts = np.repeat([area, length, 2 * length], [2, 6, 12])
    scaled = np.ldexp(values, -shifts)
    if np.any((scaled == 0) & (values != 0)):
        raise OverflowError("incompatible scales in surface moments")
    site = None if reference is None else np.ldexp(reference, -length)
    return scaled, site, area + 2 * length, length


def priority(values):
    finite = np.isfinite(values).all(axis=1)
    result = np.full(len(values), np.inf)
    if finite.any():
        try:
            scaled, _, _, _ = _normalized(values[finite], None)
        except OverflowError:
            return result
        q = _terms(scaled, 0.0)
        result[finite] = (q.hi - q.lo).max(axis=1)
    return result


def _tensor(q, density, exponent):
    lo, hi = np.empty((3, 3)), np.empty((3, 3))
    lo[_I, _J] = lo[_J, _I] = -q.hi
    hi[_I, _J] = hi[_J, _I] = -q.lo
    for t, x in ((lo, q.lo), (hi, q.hi)):
        a, b, c = x[_DIAG]
        np.fill_diagonal(t, np.maximum(0, [b + c, a + c, a + b]))
    fraction, shift = np.frexp(density)
    power = exponent + int(shift)
    return np.ldexp(lo * fraction, power), np.ldexp(hi * fraction, power)


def _sum(values, reference, density, local):
    values, reference, exponent, length = _normalized(values, reference)
    if reference is None:
        if local is None:
            c = _centroid.local_mean(values[:, :8])
        else:
            # Share the local mean before translating and rounding into model coordinates.
            c = Bounds(np.ldexp(local.lo, -length), np.ldexp(local.hi, -length))
        lo, hi = np.nextafter(c.lo, -np.inf), np.nextafter(c.hi, np.inf)
        reference = 0.5 * lo + 0.5 * hi
        offset = Bounds(lo[None] - reference, hi[None] - reference)
        correction = Bounds(fsum(values[:, 0]), fsum(values[:, 1])) * _outer(offset)[0]
    else:
        correction = 0.0
    terms = _terms(values, reference)
    pad = _PAD * np.array(list(map(fsum, terms.max_abs().T)))
    # Include gradual underflow in the scaled products and sums.
    pad += np.nextafter(0.0, 1.0) * (len(values) + 8)
    lower = np.array(list(map(fsum, terms.lo.T))) - pad
    upper = np.array(list(map(fsum, terms.hi.T))) + pad
    return _tensor(Bounds(lower, upper) - correction, density, exponent)


def summarize(origin, about, density, values, checked, previous, *, local=None):
    lo, hi = np.full((3, 3), -np.inf), np.full((3, 3), np.inf)
    if np.isfinite(values).all() and (values[:, 0] > 0).any():
        try:
            a, b = _sum(values, None if about is None else about - origin, density, local)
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
