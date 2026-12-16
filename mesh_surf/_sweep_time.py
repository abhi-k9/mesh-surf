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


def times(a, b, tol, interval=(0.0, 1.0)):
    if tol > 0 and box_distance(a, b) > tol:
        return None
    gaps = []
    for x, y in ((a, b), (b, a)):
        gaps.extend(zip(x.start.lower - y.start.upper, x.end.lower - y.end.upper))
    interval = clip(interval, gaps, tol)
    if interval is None:
        return None
    # A direction must stay fixed between the two endpoint projections.
    origin = a.start.lower
    radius = max(np.max(abs(v - origin)) for p in (a, b) for v in (p.lower, p.upper))
    directions = [*_axes(a.start, b.start), *_axes(a.end, b.end)]
    # A diagonal approach may pass every individual slab test at a common
    # time. Try the direction between closest points of the midpoint boxes.
    if tol > 0:
        t = sum(interval) * 0.5
        left, right = np.asarray(gaps).reshape(2, 3, 2) @ np.array([1 - t, t])
        delta = np.maximum(left, 0) - np.maximum(right, 0)
        d = np.hypot.reduce(delta)
        if d > 0:
            directions.append(delta / d)
    if not directions:
        return interval
    axes = np.asarray(directions).T
    positive, negative = np.maximum(axes, 0), np.minimum(axes, 0)
    gaps = []
    for x, y in ((a.start, b.start), (a.end, b.end)):
        low, high = _project(x, origin, positive, negative)
        bottom, top = _project(y, origin, positive, negative)
        gaps.append(np.concatenate((low - top, bottom - high)))
    return clip(interval, zip(*gaps), tol + _EPS * radius)
