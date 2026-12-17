"""Physical length ratios from interval bounds on two tangent frames."""

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD
from ._motion_interval import _condition, _cross


def _eigenvalues(metric, change):
    """Gershgorin bounds for G⁻¹H, similar to the symmetric G⁻½HG⁻½."""
    x, y, z, det = metric
    a, b, c = change
    p = (z * a - y * b) / det
    q = (z * b - y * c) / det
    r = (x * b - y * a) / det
    s = (x * c - y * b) / det
    # The discriminant can cancel near a repeated eigenvalue. Widen the
    # entries before multiplying them, including amplification by G⁻¹.
    size = 1 + a.max_abs() + 2 * b.max_abs() + c.max_abs()
    error = _PAD * (1 + x.max_abs() + z.max_abs()) * size / det.lo
    p, q, r, s = (Bounds(m.lo - error, m.hi + error) for m in (p, q, r, s))
    lower = np.minimum(p.lo - q.max_abs(), s.lo - r.max_abs())
    upper = np.maximum(p.hi + q.max_abs(), s.hi + r.max_abs())
    # Exploit the exact 2x2 discriminant. Keep both enclosures since
    # subtracting correlated diagonal terms may enlarge this one.
    middle = 0.5 * (p + s)
    radius = np.sqrt(np.maximum(0.0, (((p - s) * 0.5) ** 2 + q * r).hi))
    lower = np.maximum(lower, middle.lo - radius)
    upper = np.minimum(upper, middle.hi + radius)
    error = _PAD * (1 + np.maximum(abs(lower), abs(upper)))
    return lower - error, upper + error


def stretches(u, v, a, b, *, conditioned=False):
    """Bound both principal stretches at every drag fraction in a box."""
    if not conditioned:
        u, v, a, b = _condition(u, v, a, b)
    det = (_cross(u, v) ** 2).sum()
    metric = (u**2).sum(), (u * v).sum(), (v**2).sum(), det
    quadratic = (a**2).sum(), (a * b).sum(), (b**2).sum()
    endpoint = (
        2 * (u * a).sum() + quadratic[0],
        (u * b + v * a).sum() + quadratic[1],
        2 * (v * b).sum() + quadratic[2],
    )
    lo, hi = _eigenvalues(metric, endpoint)
    slow, bend = _eigenvalues(metric, quadratic)
    linear = (2 * (u * a).sum(), (u * b + v * a).sum(), 2 * (v * b).sum())
    low, _ = _eigenvalues(metric, linear)
    # For any starting unit tangent, length² = 1 + t h - t(1-t) q,
    # where h is its endpoint metric change and q its squared velocity.
    # Convexity gives the upper bound at an endpoint.
    bend = np.maximum(0, bend)
    t = np.where(
        bend > 0,
        np.clip(0.5 * (1 - lo / np.where(bend > 0, bend, 1)), 0, 1),
        np.where(lo < 0, 1.0, 0.0),
    )
    floor = 1 + t * (lo - (1 - t) * bend) - _PAD * (1 + abs(lo) + bend)
    slow = np.maximum(0.0, slow)
    tau = np.where(
        slow > 0,
        np.clip(-0.5 * low / np.where(slow > 0, slow, 1), 0, 1),
        np.where(low < 0, 1.0, 0.0),
    )
    floor = np.maximum(floor, 1 + tau * (low + tau * slow) - _PAD * (1 + abs(low) + slow))
    ceil = 1 + np.maximum(0, hi)
    valid = (det.lo > _PAD) & np.isfinite(floor) & np.isfinite(ceil)
    return np.where(valid, np.sqrt(np.maximum(0, floor)), 0.0), np.where(
        valid, np.sqrt(ceil), np.inf
    )
