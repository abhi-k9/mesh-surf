"""Compact scalar jets for the rational influence of each active control."""

from typing import NamedTuple

import numpy as np

from ._bezier import bernstein, rational_jet
from ._detail import _ORDERS
from ._lr import extraction


class BasisDerivatives(NamedTuple):
    """Rational influence and native partial derivatives at a scalar site."""

    value: float
    du: float
    dv: float
    duu: float
    duv: float
    dvv: float


def _project(ids, weights, raw):
    controls = tuple(ids)
    values = np.asarray(raw) * np.asarray(weights)
    fields = dict(zip(_ORDERS, np.column_stack((values, values.sum(axis=1)))))
    jets = rational_jet(lambda i, j: fields[i, j][None], 2)
    return {
        i: BasisDerivatives(*map(float, row))
        for i, row in zip(controls, np.vstack(jets).T)
        if row.any()
    }


def panel_jet(s, u, v, side):
    x, y = np.array([float(u)]), np.array([float(v)])
    idx = s._locate(x, y, side)[0]
    keys = s._layout.support[idx]
    cell = s.cells[idx]
    p, q = s.degree
    x = (x - cell.u0) / (cell.u1 - cell.u0)
    y = (y - cell.v0) / (cell.v1 - cell.v0)
    rows = []
    for i, j in _ORDERS:
        if i > p or j > q:
            rows.append(np.zeros(len(keys)))
            continue
        weights = np.outer(bernstein(x, p - i), bernstein(y, q - j)).ravel()
        matrix = extraction(keys, s._layout.factors, cell, i, j)
        rows.append(matrix @ weights)
    return _project((s._ids[k] for k in keys), [s._values[k][3] for k in keys], rows)
