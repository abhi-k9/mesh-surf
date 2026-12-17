"""Conservative selection of native cells in a stationary spatial index."""

import numpy as np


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


def select(index, test):
    """Outward world rounding matches the boxes returned at the leaves."""
    if index.stale:
        raise ValueError("stale collision index")
    pending = [index._tree]
    hits = []
    while pending:
        node = pending.pop()
        lo = np.nextafter(node.lower + index._frame, -np.inf)
        hi = np.nextafter(node.upper + index._frame, np.inf)
        if not test(lo, hi):
            continue
        if node.size == 1:
            hits.append(node.piece.box(index._frame))
        else:
            pending.extend((node.right, node.left))
    return tuple(hits)


def sphere_test(center, radius):
    point = vector(center)

    def touches(lo, hi):
        gap = np.maximum(0, np.maximum(lo - point, point - hi))
        return np.hypot.reduce(gap) * (1 - 16 * np.finfo(float).eps) <= radius

    return touches
