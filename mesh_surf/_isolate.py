"""Sufficient tests for at most one connected zero set in a chart-box pair."""

import numpy as np

from ._bounds import Bounds
from ._spatial import _EPS, projection


def _monotone(a, b):
    """Identify coordinates whose complementary Jacobian minor excludes zero.

    A column here encloses a positive multiple of the corresponding
    partial. Positive factors and the signs of the two Y columns cannot
    affect whether a minor contains zero.
    """
    columns = (a.du, a.dv, b.du, b.dv)
    dirs = Bounds(np.array([p.lo for p in columns]), np.array([p.hi for p in columns]))
    # Each 3x3 determinant is a tangent dotted with the other sheet's
    # normal. The deleted column is the other tangent on its own sheet.
    left, right = dirs[::2], dirs[1::2]
    i, j = [1, 2, 0], [2, 0, 1]
    normals = left[:, i] * right[:, j] - left[:, j] * right[:, i]
    minors = (dirs[[1, 0, 3, 2]] * normals[[1, 1, 0, 0]]).sum()
    return minors.min_abs() > _EPS


def _edges(part, other, axis, tol):
    """Find possible boundary contacts with this coordinate fixed.

    Restrict the projected Bernstein boxes to the two outer rows. The
    interval for any compact detail still covers the entire rectangle.
    """
    shape = (*part.nets[0, 0].shape[:2], 3)
    lo, hi = (x.reshape(shape).swapaxes(0, axis)[[0, -1]] for x in (part.lo, part.hi))
    for end, (lower, upper) in enumerate(zip(lo, hi)):
        if np.any(lower.min(axis=0) - other.upper > tol) or np.any(
            other.lower - upper.max(axis=0) > tol
        ):
            continue
        for n in (other.normal, part.normal):
            if n is None:
                continue
            a, b = other.projection(n, part.lower)
            c, d = projection(lower, upper, n, part.lower)
            if max(c - b, a - d) > tol:
                break
        else:
            yield end


class Isolation:
    """Test whether a product box contains at most one connected zero set."""

    def __init__(self, a, b, tol):
        self.a, self.b = a, b
        self.strict = _monotone(a, b)
        self.margin = tol + _EPS * max(a.size, b.size)

    def _faces(self, axes):
        for k in np.flatnonzero(axes):
            first, second = (self.a, self.b) if k < 2 else (self.b, self.a)
            for end in _edges(first, second, k % 2, self.margin):
                yield k, end

    @property
    def single(self):
        # One nonvanishing minor gives rank three and excludes internal loops.
        # The same bound applies to integrals along chords between any zeros.
        # Hence an arc cannot exit and reenter through a strictly monotone
        # coordinate. Every other potential exit must be ruled out.
        return self.strict.any() and next(self._faces(~self.strict), None) is None

    def transverse_faces(self):
        """Fixing this coordinate leaves a nonsingular three-variable solve."""
        return self._faces(self.strict)
