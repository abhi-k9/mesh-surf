"""Physical length ratios from interval bounds on two tangent frames."""

import numpy as np

from ._cell_bounds import _PAD


def _eigenvalues(metric, change):
    """Gershgorin bounds for G⁻¹H, similar to the symmetric G⁻½HG⁻½."""
    x, y, z, det = metric
    a, b, c = change
    p = (z * a - y * b) / det
    q = (z * b - y * c) / det
    r = (x * b - y * a) / det
    s = (x * c - y * b) / det
    lower = np.minimum(p.lo - q.max_abs(), s.lo - r.max_abs())
    upper = np.maximum(p.hi + q.max_abs(), s.hi + r.max_abs())
    error = _PAD * (1 + np.maximum(abs(lower), abs(upper)))
    return lower - error, upper + error
