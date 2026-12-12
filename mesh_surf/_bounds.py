"""Floating-point interval bounds on rational derivatives over parameter boxes.

All arithmetic is component-wise. The tests below use a relative roundoff
margin. This is a numerical enclosure method without directed rounding.
"""

from dataclasses import dataclass

import numpy as np

from ._diagnostics import _TOL


@dataclass(frozen=True)
class Bounds:
    lo: np.ndarray
    hi: np.ndarray

    __array_priority__ = 1000

    def __getitem__(self, key):
        return Bounds(self.lo[key], self.hi[key])

    def __add__(self, other):
        if isinstance(other, Bounds):
            return Bounds(self.lo + other.lo, self.hi + other.hi)
        return Bounds(self.lo + other, self.hi + other)

    __radd__ = __add__

    def __neg__(self):
        return Bounds(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, Bounds):
            a, b = self.lo * other, self.hi * other
            return Bounds(np.minimum(a, b), np.maximum(a, b))
        a, b = self.lo * other.lo, self.lo * other.hi
        c, d = self.hi * other.lo, self.hi * other.hi
        return Bounds(
            np.minimum(np.minimum(a, b), np.minimum(c, d)),
            np.maximum(np.maximum(a, b), np.maximum(c, d)),
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Bounds):
            # Only divide by weights and lengths with a positive lower bound.
            good = other.lo > 0
            return self * Bounds(
                np.where(good, 1 / other.hi, np.nan), np.where(good, 1 / other.lo, np.nan)
            )
        return self * (1.0 / other)

    def __pow__(self, p):
        if p == 2:
            return Bounds(self.min_abs() ** 2, self.max_abs() ** 2)
        if p == 3:
            return Bounds(self.lo**3, self.hi**3)
        raise ValueError("only squares and cubes are used in the bounds")

    def min_abs(self):
        return np.maximum(0.0, np.maximum(self.lo, -self.hi))

    def max_abs(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def sum(self):
        return Bounds(self.lo.sum(axis=-1), self.hi.sum(axis=-1))


def _unit_box(cross):
    # Each normalized component is monotone in its own coordinate.
    # The extrema in the other two occur at minimum or maximum magnitude.
    axes = [1, 2, 0], [2, 0, 1]
    lo, hi = (np.hypot(x[:, axes[0]], x[:, axes[1]]) for x in (cross.min_abs(), cross.max_abs()))
    a = cross.lo / np.hypot(cross.lo, np.where(cross.lo < 0, lo, hi))
    b = cross.hi / np.hypot(cross.hi, np.where(cross.hi > 0, lo, hi))
    return Bounds(np.where(np.isnan(a), -1.0, a), np.where(np.isnan(b), 1.0, b))


def passes(fields, offset, reference):
    """Sufficient conditions for regularity, orientation and a focal-free path."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        h = fields[0, 0]
        w = h[:, 3:]
        point = h[:, :3] / w

        def residual(key):
            f = fields[key]
            return f[:, :3] - point * f[:, 3:]

        # Work with w times each tangent. Terms involving first derivatives
        # of w drop out when projecting second partials onto the normal.
        a, b = residual((1, 0)), residual((0, 1))
        sa = a.max_abs().max(axis=-1, keepdims=True)
        sb = b.max_abs().max(axis=-1, keepdims=True)
        a, b = a / sa, b / sb
        i, j = [1, 2, 0], [2, 0, 1]
        cross = a[:, i] * b[:, j] - b[:, i] * a[:, j]
        squared = (cross**2).sum()
        ok = (squared.lo > _TOL**2) & np.isfinite(squared.hi)
        if reference is not None:
            ok &= (cross * reference).sum().lo > _TOL * np.sqrt(squared.hi)
        if not offset:
            return ok

        # w^2 (I - d II) is congruent to Id - d S. A 2x2 matrix with
        # positive diagonals and positive determinant is positive definite.
        normal = _unit_box(cross)

        def bend(key, x, y):
            return offset * (normal * (residual(key) / x / y * w)).sum()

        uu, vv = (a**2).sum(), (b**2).sum()
        x = uu.lo - bend((2, 0), sa, sa).hi - _TOL * uu.hi
        z = vv.lo - bend((0, 2), sb, sb).hi - _TOL * vv.hi
        y = ((a * b).sum() - bend((1, 1), sa, sb)).max_abs()
        det_ok = np.sqrt(x) * np.sqrt(z) > y + _TOL
        return ok & (x > 0) & (z > 0) & np.isfinite(x) & np.isfinite(z) & det_ok
