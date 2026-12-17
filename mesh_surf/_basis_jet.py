"""Compact scalar jets for the rational influence of each active control."""

from typing import NamedTuple

import numpy as np

from ._bezier import bernstein, rational_jet
from ._corner import add_transformed, detail_coordinates
from ._detail import _ORDERS, _basis_orders, _profile
from ._fan import CORNERS
from ._lr import extract_1d
from ._pole_frames import directions, offsets


class BasisDerivatives(NamedTuple):
    """Rational influence and native partial derivatives at a scalar site."""

    value: float
    du: float
    dv: float
    duu: float
    duv: float
    dvv: float


def tangent_components(surface, site):
    """Fields and orientations of a validated scalar tangent-frame site."""
    if len(site) == 3:
        chart, x, y = site
        if (x, y) in CORNERS and (chart, CORNERS.index((x, y))) in surface._singular:
            return (("duu", 1 - 2 * float(x)), ("dvv", 1 - 2 * float(y)))
    return (("du", 1.0), ("dv", 1.0))


class _DirectionRow(NamedTuple):
    value: float
    du: float
    dv: float


def _project(ids, weights, raw, *, first_only=False):
    controls = tuple(ids)
    values = np.asarray(raw) * np.asarray(weights)
    fields = dict(zip(_ORDERS, np.column_stack((values, values.sum(axis=1)))))
    jets = rational_jet(lambda i, j: fields[i, j][None], 1 if first_only else 2)
    row_type = _DirectionRow if first_only else BasisDerivatives
    return {
        i: row_type(*map(float, row)) for i, row in zip(controls, np.vstack(jets).T) if row.any()
    }


def panel_jet(s, u, v, side):
    x, y = np.array([float(u)]), np.array([float(v)])
    idx = s._locate(x, y, side)[0]
    keys = s._layout.support[idx]
    cell = s.cells[idx]
    p, q = s.degree
    x = (x - cell.u0) / (cell.u1 - cell.u0)
    y = (y - cell.v0) / (cell.v1 - cell.v0)

    # The same one-dimensional factors recur across tensor rows. Evaluate
    # each distinct knot vector once per axis and derivative order.
    def axis(d, t, degree):
        a, b = cell.span(d)
        knots = [k[d] for k in keys]
        unique = dict.fromkeys(knots)
        rows = []
        for order in range(3):
            if degree < order:
                rows.append(np.zeros(len(keys)))
                continue
            basis = bernstein(t, degree - order)[0]
            data = {k: extract_1d(k, a, b, order) @ basis for k in unique}
            rows.append(np.array([data[k] for k in knots]))
        return rows

    bu, bv = axis(0, x, p), axis(1, y, q)
    factors = np.array([s._layout.factors[k] for k in keys])
    rows = [factors * bu[i] * bv[j] for i, j in _ORDERS]
    return _project((s._ids[k] for k in keys), [s._values[k][3] for k in keys], rows)


def _detail_columns(detail, window, u, v, side):
    """Return active added control IDs and scalar jets in profile coordinates."""
    lr = detail.lr
    if lr is not None:
        for (cell,), _, _, _, s, t in lr._blocks(u, v, side):
            keys = lr._keys(cell)
            rows = []
            for i, j in _ORDERS:
                b = np.outer(bernstein(s, 3 - i), bernstein(t, 3 - j)).ravel()
                rows.append(lr._matrix(cell, keys, i, j) @ b)
            return [lr.ids[k] for k in keys], detail.gain * np.asarray(rows)
        return (), None
    rows, levels, s, t = detail.select(window, u, v)
    if not len(rows):
        return (), None
    level = levels[0]
    k = 4.0**level
    x = _profile(s * k, window.scales[0] * k, 2, window.sharp_axis == 0)
    y = _profile(t * k, window.scales[1] * k, 2, window.sharp_axis == 1)
    jet = detail.gain * np.array([x[i] * y[j] for i, j in _ORDERS])
    if not level:
        return detail.handles[:1], jet
    outer = -jet
    outer[0] += detail.gain
    return detail.handles[level - 1 : level + 1], np.hstack((outer, jet))


def _base_columns(matrix, u, v):
    p = len(matrix) - 1
    bu, bv = _basis_orders(u, p, 2), _basis_orders(v, p, 2)
    rows = []
    for i, j in _ORDERS:
        net = matrix
        for axis, n in enumerate((i, j)):
            for d in range(n):
                net = np.diff(net, axis=axis) * (2 * (p - d))
        rows.append(np.einsum("i,j,ijk->k", bu[i][0], bv[j][0], net))
    return np.array(rows)


def mesh_jet(s, chart, u, v, side, *, scaled=False):
    f, u, v, _, q = s._locate(chart, float(u), float(v), side)
    key = f, q[0]
    a, b = CORNERS[q[0]]
    ids, matrix = s._cells[key]
    raw = _base_columns(matrix, 2 * u - a, 2 * v - b)
    if scaled and key in s._singular:
        sites, x, y = offsets(key, (a, b), s._in_cell.get(key, ()), u, v)
        if len(sites):
            # The compact additions are constant here. Keep their value
            # in the rational denominator while factoring only the base.
            nets = {(1, 0): 6 * np.diff(matrix, axis=0), (0, 1): 6 * np.diff(matrix, axis=1)}
            raw[1:3] = np.vstack(tuple(directions(nets, (a, b), x, y)))
    columns = dict(zip(ids, raw.T))
    transformed = None
    for detail in s._in_cell.get(key, ()):
        window = detail.windows[key]
        mapped = key in s._regular and window.sharp_axis is None
        if mapped:
            if transformed is None:
                transformed = detail_coordinates(
                    u, v, (a, b), s._regular[key], 2, g2=s.corner_rule == "g2"
                )
            x, y, first, second = transformed
        else:
            x, y = u, v
        handles, extra = _detail_columns(detail, window, x, y, side)
        if not handles:
            continue
        if mapped:
            target = np.zeros_like(extra)
            add_transformed(
                dict(zip(_ORDERS, target[:, None])),
                dict(zip(_ORDERS, extra[:, None])),
                first,
                second,
            )
            extra = target
        columns.update(zip(handles, extra.T))
        donated = extra.sum(axis=1)
        for i, w in detail.donors.items():
            columns[i] -= w * donated
    data = np.array(list(columns.values())).T
    if key in s._singular and u[0] == a and v[0] == b:
        data[[1, 2, 4]] = 0.0
    return _project(columns, [s._values[i][3] for i in columns], data, first_only=scaled)
