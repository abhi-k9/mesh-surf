"""Time Bernstein hulls for interval enclosures of the moving Jacobian."""

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD


def _cross(a, b):
    i, j = [1, 2, 0], [2, 0, 1]
    return a[:, i] * b[:, j] - a[:, j] * b[:, i]


def _scale(a, b):
    scale = a.max_abs().max(axis=1, keepdims=True)
    return tuple(Bounds(x.lo / scale, x.hi / scale) for x in (a, b))


def _condition(u, v, a, b):
    """Apply one constant shear per box to both fields before forming products."""
    u, a = _scale(u, a)
    v, b = _scale(v, b)
    x, y = (z.lo * 0.5 + z.hi * 0.5 for z in (u, v))
    xx, yy, xy = ((i * j).sum(axis=1, keepdims=True) for i, j in ((x, x), (y, y), (x, y)))
    active = xy**2 > 0.5 * xx * yy
    if active.any():
        factor = np.where(active, xy / np.where(active, xx, 1.0), 0.0)

        def transform(first, second):
            value = second - first * factor
            # Subtraction error is measured before cancellation.
            slack = _PAD * (second.max_abs() + first.max_abs() * abs(factor)) * active
            return Bounds(value.lo - slack, value.hi + slack)

        v, b = _scale(transform(u, v), transform(a, b))
    return u, v, a, b


def _time_controls():
    ends = np.arange(1, 17) / 16
    starts = ends - 1 / 16
    return np.r_[ends, (starts + ends) * 0.5][:, None], np.r_[ends**2, starts * ends][:, None]


_TIME_LINEAR, _TIME_SQUARE = _time_controls()


def _time_angle(n, linear, quad, squared, a, b):
    # Sixteen dyadic spans. Restrict the transverse vector and its positive
    # projected denominator together. The omitted first ordinate has zero turn.
    x, y = _TIME_LINEAR, _TIME_SQUARE
    denominator = 1 + x * a + y * b - _PAD * (1 + abs(a) + abs(b))
    r, s = _cross(n, linear), _cross(n, quad)
    transverse = r[None] * x[:, :, None] + s[None] * y[:, :, None]
    upper = np.hypot.reduce(transverse.max_abs(), axis=2) / squared.lo
    ratios = np.where(denominator > 0, np.arctan2(upper + _PAD, denominator) + _PAD, np.inf)
    return ratios.max(axis=0)


def _time_growth(n, linear, quad, squared):
    """Norm of the restricted time hull over sixteen equal spans."""
    x, y = _TIME_LINEAR[..., None], _TIME_SQUARE[..., None]
    delta = linear[None] * x + quad[None] * y
    vectors = n[None] + delta
    norm = np.hypot.reduce(vectors.max_abs(), axis=2)
    return np.maximum(1, norm.max(axis=0) / np.sqrt(squared.lo))


def swept(u, v, du, dv, *, target=0.0, expansion=False, growth_target=np.inf, conditioned=False):
    """Lower projected area ratio and upper normal angle over t in [0,1]."""
    if not conditioned:
        u, v, du, dv = _condition(u, v, du, dv)
    n = _cross(u, v)
    linear = _cross(u, dv) + _cross(du, v)
    quad = _cross(du, dv)
    # A parametric quadratic lies inside its three Bernstein ordinates.
    # N(t) - N(0) has controls zero, linear/2 and linear + quad.
    squared = (n**2).sum()
    lower = np.ones(len(n.lo))
    growth = np.ones_like(lower)
    transverse = np.zeros_like(lower)
    for change in (linear * 0.5, linear + quad):
        projected = 1 + (n * change).sum() / squared
        lower = np.minimum(lower, projected.lo)
        cross = _cross(n, change)
        lateral = np.hypot.reduce(cross.max_abs(), axis=1) / squared.lo
        transverse = np.maximum(transverse, lateral)
        if expansion:
            # A quadratic vector stays in its time control hull. Split
            # each ordinate into components along and across N(0).
            direct = np.hypot.reduce((n + change).max_abs(), axis=1) / np.sqrt(squared.lo)
            growth = np.maximum(growth, np.minimum(direct, np.hypot(projected.max_abs(), lateral)))
    # Keep the correlation between t and t^2. Their nonnegative factors
    # let us minimize the polynomial made of the two lower coefficients.
    a = ((n * linear).sum() / squared).lo
    b = ((n * quad).sum() / squared).lo
    t = np.where(
        b > 0, np.clip(-0.5 * a / np.where(b > 0, b, 1), 0, 1), np.where(a + b < 0, 1.0, 0.0)
    )
    critical = 1 + t * (a + t * b) - _PAD * (1 + abs(a) + abs(b))
    lower = np.maximum(lower, critical)
    lower -= _PAD * (1 + abs(lower))
    valid = (squared.lo > _PAD**2) & np.isfinite(lower) & np.isfinite(transverse)
    angle = np.arctan2(transverse + _PAD, lower) + _PAD
    redo = np.flatnonzero(valid & (lower > 0) & (angle > target))
    if len(redo):
        tighter = _time_angle(n[redo], linear[redo], quad[redo], squared[redo], a[redo], b[redo])
        angle[redo] = np.fmin(angle[redo], tighter)
    result = np.where(valid, lower, -np.inf), np.where(valid & (lower > 0), angle, np.inf)
    if not expansion:
        return result
    redo = np.flatnonzero(valid & (growth > growth_target))
    if len(redo):
        tight = _time_growth(n[redo], linear[redo], quad[redo], squared[redo])
        growth[redo] = np.fmin(growth[redo], tight)
    return *result, np.where(valid & np.isfinite(growth), growth * (1 + _PAD) + _PAD, np.inf)
