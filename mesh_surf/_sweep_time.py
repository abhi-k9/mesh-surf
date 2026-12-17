"""Clip a common drag interval against conservative projected gaps."""

import numpy as np

from ._intersect import _axes
from ._spatial import _EPS


def clip(interval, gaps, tolerance):
    """Intersect linear inequalities gap(t) <= tolerance on a closed interval.

    Endpoints are lower bounds on signed separation. The same affine
    interpolation bounds every pair of sites, even if extrema change.
    """
    lo, hi = interval
    for start, end in gaps:
        pad = _EPS * max(abs(start), abs(end), tolerance)
        a, b = start - tolerance - pad, end - tolerance - pad
        if min(a, b) > 0:
            return None
        if a > 0 or b > 0:
            scale = max(abs(a), abs(b))
            root = (a / scale) / (a / scale - b / scale)
            if a > 0:
                lo = max(lo, float(root - _EPS))
            else:
                hi = min(hi, float(root + _EPS))
            if hi < lo:
                return None
    return lo, hi


def _project(piece, origin, positive, negative):
    """Support bounds on a batch of fixed directions."""
    lo = piece.lo - origin
    hi = piece.hi - origin
    return (lo @ positive + hi @ negative).min(axis=0), (hi @ positive + lo @ negative).max(axis=0)


def box_distance(a, b):
    """Euclidean distance between axis-aligned boxes, with outward slack."""
    gap = np.maximum(0, np.maximum(a.lower - b.upper, b.lower - a.upper))
    return float(np.hypot.reduce(gap) * (1 - _EPS))


def _slabs(a, b):
    gaps = []
    for x, y in ((a, b), (b, a)):
        gaps.extend(zip(x.start.lower - y.start.upper, x.end.lower - y.end.upper))
    return gaps


def _minimum_gap(gaps):
    """Bound the minimum of the maximum of signed linear gaps.

    Every convex combination of signed gaps is a distance lower bound.
    Blend increasing and decreasing lines to make a constant lower bound.
    """
    rows = np.asarray(gaps)
    scale = np.abs(rows).max()
    if scale == 0 or not np.isfinite(scale):
        return 0.0
    lines = rows / scale
    best = lines.min(axis=1).max()
    slopes = lines[:, 1] - lines[:, 0]
    up = slopes > 0
    down = slopes < 0
    if up.any() and down.any():
        positive = slopes[up, None]
        negative = -slopes[down]
        mix = negative / (positive + negative)
        value = mix * lines[up, 0, None] + (1 - mix) * lines[down, 0]
        best = max(best, value.max())
    return max(0.0, float((best - _EPS) * scale))


def path_distance(a, b, *, cutoff=np.inf):
    slabs = _slabs(a, b)
    lower = _minimum_gap(slabs)
    if lower >= cutoff:
        return lower
    projected, pad = _supports(a, b, slabs, 0.5)
    return max(lower, _minimum_gap(projected) - pad if len(projected) else 0.0)


def times(a, b, tol, interval=(0.0, 1.0)):
    if tol > 0 and box_distance(a, b) > tol:
        return None
    gaps = _slabs(a, b)
    interval = clip(interval, gaps, tol)
    if interval is None:
        return None
    projected, pad = _supports(a, b, gaps, sum(interval) * 0.5 if tol > 0 else None)
    return clip(interval, projected, tol + pad)


def _supports(a, b, gaps, t):
    # A direction must stay fixed between the two endpoint projections.
    origin = a.start.lower
    radius = max(np.max(abs(v - origin)) for p in (a, b) for v in (p.lower, p.upper))
    directions = [*_axes(a.start, b.start), *_axes(a.end, b.end)]
    # A diagonal approach may pass every individual slab test at a common
    # time. Try the direction between closest points of the midpoint boxes.
    if t is not None:
        left, right = np.asarray(gaps).reshape(2, 3, 2) @ np.array([1 - t, t])
        delta = np.maximum(left, 0) - np.maximum(right, 0)
        d = np.hypot.reduce(delta)
        if d > 0:
            directions.append(delta / d)
    if not directions:
        return (), 0.0
    axes = np.asarray(directions).T
    positive, negative = np.maximum(axes, 0), np.minimum(axes, 0)
    gaps = []
    for x, y in ((a.start, b.start), (a.end, b.end)):
        low, high = _project(x, origin, positive, negative)
        bottom, top = _project(y, origin, positive, negative)
        gaps.append(np.concatenate((low - top, bottom - high)))
    return np.asarray(gaps).T, _EPS * radius


def witness_support(a, b, sample):
    """Signed lower bounds along the measured direction from first to second."""
    delta = np.asarray(sample.separation)
    length = np.hypot.reduce(delta)
    if length == 0:
        return 0.0, 0.0
    n = delta / length

    def gap(x, y):
        origin = x.lower
        radius = max(np.max(abs(v - origin)) for v in (x.upper, y.lower, y.upper))
        return y.projection(n, origin)[0] - x.projection(n, origin)[1] - _EPS * radius

    return gap(a.start, b.start), gap(a.end, b.end)
