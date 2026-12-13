"""Identify retained integration leaves affected by control edits."""

import numpy as np

from ._fan import CORNERS
from .panel import SplinePanel
from .spline_mesh import SplineMesh


def snapshot(source):
    if isinstance(source, SplinePanel):
        # Edits replace homogeneous vectors. A shallow snapshot detects
        # every changed handle even across multiple revisions.
        return source._layout, source._values.copy()
    return source._next, source._values.copy()


def changed_rows(source, saved, state):
    if isinstance(source, SplineMesh):
        if source._next != saved[0] or source._values.keys() != saved[1].keys():
            raise ValueError("rebuild integration after a layout change")
        # Donors are shared by every incident window of a detail. The
        # extraction incidences cover those windows, including both seams.
        touched = {
            key
            for i, h in saved[1].items()
            if source._values[i] is not h
            for key in source._incident[i]
        }
        affected = np.zeros(len(state.labels), dtype=bool)
        low, high = state.elements.transpose(1, 0, 2)
        for chart, k in touched:
            corner = 0.5 * np.array(CORNERS[k])
            affected |= (state.labels == chart) & ((low < corner + 0.5) & (high > corner)).all(
                axis=1
            )
        return np.flatnonzero(affected)
    if saved[0] is not source._layout:
        raise ValueError("rebuild integration after a layout change")
    affected = np.zeros(len(state.labels), dtype=bool)
    low, high = state.elements.transpose(1, 0, 2)
    for key, point in saved[1].items():
        if source._values[key] is point:
            continue
        u, v = key
        affected |= ((low < [u[-1], v[-1]]) & (high > [u[0], v[0]])).all(axis=1)
    return np.flatnonzero(affected)
