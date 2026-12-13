"""Per-element covariance of the area-weighted surface image."""

import numpy as np

from ._cell_bounds import _PAD

_I, _J = np.triu_indices(3)
_DIAG = _I == _J


def covariance(fields, area, variation, radius, low, high, sites, shift, tri):
    # A displacement bound always gives a variance bound. Cauchy-Schwarz
    # handles mixed entries, even when the Jacobian may vanish.
    limit = variation[:, _I] * variation[:, _J] * (1 + 8 * _PAD)
    lower = np.where(_DIAG, 0.0, -limit)

    # L uses the center of the derivative box. Evaluate E[L L^T]
    # under uniform UV measure from rectangle or triangle covariance.
    slope = fields.lo * 0.5 + fields.hi * 0.5
    if tri is None:
        vectors = slope * (high - low)[:, :, None]
    else:
        corners = tri[:, :, 0] * 0.5 + tri[:, :, 1] * 0.5
        vectors = (corners - sites[:, None]) @ slope
    linear = (vectors[:, :, _I] * vectors[:, :, _J]).sum(axis=1) / 12

    # D = P - P(site). Bound |D-L|, accounting for the sampled
    # centroid and uncertain corner positions of a split triangle.
    distance = np.maximum(sites - low, high - sites)
    error = (
        (fields.hi - fields.lo) * 0.5 * distance[:, :, None] + abs(slope) * (2 * shift)[:, :, None]
    ).sum(axis=1)
    remainder = error[:, _I] * variation[:, _J] + (variation[:, _I] + error[:, _I]) * error[:, _J]
    # Reweighting D D^T costs at most range(J) / E[J] times the
    # largest product. Subtract the bounded weighted mean outer product.
    ratio = (fields.maximum - fields.minimum) / area[:, 0]
    remainder += limit * (ratio[:, None] + 16 * _PAD) + radius[:, _I] * radius[:, _J]
    lo = np.maximum(lower, linear - remainder)
    hi = np.minimum(limit, linear + remainder)
    valid = (lo <= hi) & (remainder >= 0) & np.isfinite(remainder)
    return np.column_stack((np.where(valid, lo, lower), np.where(valid, hi, limit)))
