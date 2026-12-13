"""Identify retained integration leaves affected by control edits."""

import numpy as np

from .panel import SplinePanel


def snapshot(source):
    if isinstance(source, SplinePanel):
        # Edits replace homogeneous vectors. A shallow snapshot detects
        # every changed handle even across multiple revisions.
        return source._layout, source._values.copy()
    return None


def changed_rows(source, saved, state):
    if saved is None or saved[0] is not source._layout:
        raise ValueError("rebuild integration after a layout change")
    affected = np.zeros(len(state.labels), dtype=bool)
    low, high = state.elements.transpose(1, 0, 2)
    for key, point in saved[1].items():
        if source._values[key] is point:
            continue
        u, v = key
        affected |= ((low < [u[-1], v[-1]]) & (high > [u[0], v[0]])).all(axis=1)
    return np.flatnonzero(affected)
