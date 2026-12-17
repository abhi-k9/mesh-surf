"""Conservative selection of native cells in a stationary spatial index."""

import numpy as np

from ._lr import RefinementError
from ._spatial import SurfaceBox, count
from ._sweep_time import clip


def vector(value):
    if np.iscomplexobj(value):
        raise ValueError("expected a finite XYZ vector")
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected a finite XYZ vector")
    return v


def box_test(lower, upper, tolerance):
    a, b = vector(lower), vector(upper)
    if np.any(a > b):
        raise ValueError("lower bounds must not exceed upper bounds")
    if tolerance:
        a, b = np.nextafter(a - tolerance, -np.inf), np.nextafter(b + tolerance, np.inf)
    return lambda lo, hi: np.all(lo <= b) and np.all(hi >= a)


def select(index, test, max_candidates):
    """Outward world rounding matches the boxes returned at the leaves."""
    if index.stale:
        raise ValueError("stale collision index")
    limit = None if max_candidates is None else count(max_candidates, "max_candidates")
    pending = [index._tree]
    hits = []
    while pending:
        node = pending.pop()
        lo = np.nextafter(node.lower + index._frame, -np.inf)
        hi = np.nextafter(node.upper + index._frame, np.inf)
        if not test(lo, hi):
            continue
        if node.size == 1:
            if limit is not None and len(hits) >= limit:
                raise RefinementError("selection exceeds max_candidates")
            part = node.piece
            hits.append(
                SurfaceBox(
                    part.source.chart, part.cell, tuple(map(float, lo)), tuple(map(float, hi))
                )
            )
        else:
            pending.extend((node.right, node.left))
    return tuple(hits)


def sphere_test(center, radius):
    point = vector(center)

    def touches(lo, hi):
        gap = np.maximum(0, np.maximum(lo - point, point - hi))
        return np.hypot.reduce(gap) * (1 - 16 * np.finfo(float).eps) <= radius

    return touches


def plane_test(normal, offset, tolerance):
    n = vector(normal)
    scale = max(abs(n))
    if not scale or np.ndim(offset) or np.iscomplexobj(offset) or not np.isfinite(float(offset)):
        raise ValueError("expected a nonzero normal and finite offset")
    n = n / scale
    d = float(offset) / scale
    limit = tolerance * np.linalg.norm(n)
    pos, neg = np.maximum(n, 0), np.minimum(n, 0)

    def touches(lo, hi):
        margin = limit + 32 * np.finfo(float).eps * (np.maximum(abs(lo), abs(hi)) @ abs(n) + abs(d))
        return lo @ pos + hi @ neg + d <= margin and hi @ pos + lo @ neg + d >= -margin

    return touches


def segment_test(start, end, tolerance):
    a, b = vector(start), vector(end)

    def touches(lo, hi):
        gaps = (*zip(a - hi, b - hi), *zip(lo - a, lo - b))
        return clip((0.0, 1.0), gaps, tolerance) is not None

    return touches
