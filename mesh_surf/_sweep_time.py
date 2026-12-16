"""Clip a common drag interval against conservative projected gaps."""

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


def times(a, b, tol, interval=(0.0, 1.0)):
    gaps = []
    for x, y in ((a, b), (b, a)):
        gaps.extend(zip(x.start.lower - y.start.upper, x.end.lower - y.end.upper))
    return clip(interval, gaps, tol)
