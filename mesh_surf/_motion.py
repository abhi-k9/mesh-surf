"""Differential previews of fixed-weight edits in the original chart atlas."""

from copy import copy
from typing import NamedTuple

import numpy as np

from ._fan import CORNERS
from ._lr import Cell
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


class FoldSample(NamedTuple):
    """Minimum signed projected area ratio and earliest minimizing drag fraction."""

    ratio: np.ndarray
    fraction: np.ndarray


def fold_sample(move, args, side):
    """Minimize the quadratic projected Jacobian along each control segment."""
    _, a, b = move._owner._evaluate(*args, side, 1, local=True)
    _, c, d = preview(move)._evaluate(*args, side, 1, local=True)
    with np.errstate(all="ignore"):
        sx, sy = (np.max(abs(x), axis=-1, keepdims=True) for x in (a, b))
        a, b = a / sx, b / sy
        u, v = c / sx - a, d / sy - b
        n = np.cross(a, b)
        squared = np.sum(n * n, axis=-1)
        if not np.all(squared > (64 * np.finfo(float).eps) ** 2):
            raise ValueError("singular initial tangent frame")
        linear = np.sum(n * (np.cross(u, b) + np.cross(a, v)), axis=-1) / squared
        quadratic = np.sum(n * np.cross(u, v), axis=-1) / squared
        endpoint = np.where(linear + quadratic < 0, 1.0, 0.0)
        t = np.where(quadratic > 0, np.clip(-0.5 * linear / quadratic, 0, 1), endpoint)
        ratio = 1 + t * (linear + t * quadratic)
    if not np.isfinite(ratio).all():
        raise ValueError("projected area exceeds floating-point range")
    return FoldSample(ratio, t)


class MoveWindow(NamedTuple):
    """One closed native rectangle in a conservative cover of a control edit."""

    chart: int | None
    bounds: Cell


def windows(surface, updates):
    if isinstance(surface, SplinePanel):
        ids = {i for key, _ in updates for i in surface._layout.incident(key)}
        return tuple(MoveWindow(None, surface.cells[i]) for i in sorted(ids))
    keys = {key for i, _ in updates for key in surface._incident[i]}
    return tuple(
        MoveWindow(f, Cell(*(z for v in CORNERS[k] for z in (0.5 * v, 0.5 * v + 0.5))))
        for f, k in sorted(keys)
    )
