"""Identify retained integration leaves affected by control edits."""

from dataclasses import replace

import numpy as np

from ._cell_bounds import _hits
from ._fan import CORNERS
from .panel import SplinePanel
from .spline_mesh import SplineMesh


def snapshot(source):
    if isinstance(source, SplinePanel):
        # Edits replace homogeneous vectors. A shallow snapshot detects
        # every changed handle even across multiple revisions.
        return source._layout, source._values.copy()
    return {i: tuple(source._incident[i]) for i in source._values}, source._values.copy()


def needs_recut(source, saved):
    # A compact edit can switch a profile on or off without changing IDs.
    return isinstance(source, SplineMesh) or saved[0] is not source._layout


def changed_rows(source, saved, state):
    if isinstance(source, SplineMesh):
        # Include retired IDs from the last snapshot. Insertions can change
        # the profile spans even when they preserve the image.
        touched = set()
        for i in saved[1].keys() | source._values.keys():
            if source._values.get(i) is not saved[1].get(i):
                touched.update(saved[0].get(i, ()))
                touched.update(source._incident.get(i, ()))
        affected = np.zeros(len(state.labels), dtype=bool)
        low, high = state.elements.transpose(1, 0, 2)
        for chart, k in touched:
            corner = 0.5 * np.array(CORNERS[k])
            affected |= (state.labels == chart) & ((low < corner + 0.5) & (high > corner)).all(
                axis=1
            )
        return np.flatnonzero(affected)
    affected = np.zeros(len(state.labels), dtype=bool)
    low, high = state.elements.transpose(1, 0, 2)
    for key in saved[1].keys() | source._values.keys():
        if source._values.get(key) is saved[1].get(key) and source._layout.factors.get(
            key
        ) == saved[0].factors.get(key):
            continue
        u, v = key
        affected |= ((low < [u[-1], v[-1]]) & (high > [u[0], v[0]])).all(axis=1)
    return np.flatnonzero(affected)


def recut(state, rows, roots, labels, budget):
    """Preserve refinement while aligning affected rectangles to new knot spans."""
    if not len(rows):
        return state, rows
    pieces = []
    parents = []
    for chart in np.unique(state.labels[rows]):
        selected = rows[state.labels[rows] == chart]
        low, high = state.elements[selected].transpose(1, 0, 2)
        group = roots[labels == chart]
        for ids, local in _hits(group.transpose(0, 2, 1).reshape(-1, 4), low, high):
            budget -= len(ids)
            if budget < 0:
                raise ValueError("max_elements is too small for the updated partition")
            pieces.append(
                np.stack(
                    (np.maximum(group[ids, 0], low[local]), np.minimum(group[ids, 1], high[local])),
                    axis=1,
                )
            )
            parents.append(selected[local])
    parents = np.concatenate(parents)
    keep = np.ones(len(state.labels), dtype=bool)
    keep[rows] = False
    ids = np.r_[np.flatnonzero(keep), parents]
    cells = np.concatenate([state.elements[keep], *pieces])
    updated = replace(
        state,
        elements=cells,
        labels=state.labels[ids],
        levels=state.levels[ids],
        values=state.values[ids],
    )
    return updated, np.arange(len(ids) - len(parents), len(ids))
