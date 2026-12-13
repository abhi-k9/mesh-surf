"""Differential previews of fixed-weight edits in the original chart atlas."""

from copy import copy

from .panel import SplinePanel


def _geometry(surface, values):
    """Evaluation-only view. Keep the topology but isolate all geometry caches."""
    view = copy(surface)
    view._values = values
    if isinstance(surface, SplinePanel):
        view._cells = {}
    else:
        view._nets = {}
        view._in_cell = surface._in_cell.copy()
        view._details = surface._details.copy()
        for site, detail in surface._details.items():
            if detail.lr is None:
                continue
            clone = copy(detail)
            clone.lr = copy(detail.lr)
            clone.lr._nets = {}
            view._details[site] = clone
            for key in detail.windows:
                view._in_cell[key] = [clone if d is detail else d for d in view._in_cell[key]]
    return view


def preview(move):
    values = move._owner._values.copy()
    values.update(move._updates)
    return _geometry(move._owner, values)
