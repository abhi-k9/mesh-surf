"""Replace one compact face profile by its locally refined cubic basis."""

from operator import index
from typing import NamedTuple

import numpy as np

from ._bezier import bernstein, tensor_field
from ._lr import KnotMesh, Layout, Line, RefinementError, extraction, tensor_basis

_KNOTS = (0.25,) * 3 + tuple(i / 16 for i in range(4, 13)) + (0.75,) * 3


class ChartEdit(NamedTuple):
    created: tuple
    retired: tuple


class ChartBasis:
    """A flat LR restriction that vanishes to second order at its outer boundary.

    A sum of the five interior cubic B-splines equals the plateau profile.
    Its tensor product consists of 25 functions. Keep a complete layout for
    mesh validation, but only assign public controls to the participating rows.
    """

    def __init__(self, layout, scales, ids):
        self.layout = layout
        self.scales = scales
        self.ids = ids
        self._matrices = {}

    @classmethod
    def initial(cls):
        mesh = KnotMesh.tensor(_KNOTS, _KNOTS)
        factors = tensor_basis(_KNOTS, _KNOTS, (3, 3))
        interior = {
            key: 1.0
            for key in factors
            if all(k.count(0.25) <= 1 and k.count(0.75) <= 1 for k in key)
        }
        return cls(Layout(mesh, factors, (3, 3)), interior, {})

    def insert(self, axis, value, start, end, continuity, values, next_id, seed):
        if axis not in ("u", "v"):
            raise ValueError("axis must be 'u' or 'v'")
        x, a, b = map(float, (value, start, end))
        if not (0.25 < x < 0.75 and 0.25 <= a < b <= 0.75):
            raise ValueError("chart knots must lie inside the central half of the chart")
        try:
            continuity = index(continuity)
        except TypeError as exc:
            raise ValueError("continuity must be 0, 1 or 2") from exc
        if continuity not in (0, 1, 2):
            raise ValueError("continuity must be 0, 1 or 2")
        line = Line(int(axis == "v"), x, a, b, 3 - continuity)
        old = self.layout
        mesh, smooth = old.mesh.edit(line)
        if smooth:
            raise RefinementError("chart insertion can only increase multiplicity")
        if mesh is old.mesh and self.ids:
            return self, {}
        if mesh is not old.mesh:
            factors = mesh.split(old.factors)
            layout = Layout(mesh, factors, (3, 3), previous=old)
            if any(len(k) != 16 for k in layout.support):
                raise RefinementError("segment would exceed the bicubic support limit")
            layout.check_continuity(line)
        else:
            layout = old
        data = {
            k: scale * np.r_[1.0, values[self.ids[k]] if self.ids else seed]
            for k, scale in self.scales.items()
        }
        payload = mesh.split(data)
        if mesh is not old.mesh and payload.keys() == self.scales.keys():
            raise RefinementError("segment is too short to split a detail basis")
        if not payload.keys() <= layout.factors.keys():
            raise RefinementError("incompatible chart refinement")
        scales, ids, created = {}, {}, {}
        for key, row in payload.items():
            scales[key] = row[0]
            if key in self.ids and row[0] == self.scales[key]:
                ids[key] = self.ids[key]
            else:
                h = row[1:] / row[0]
                if not np.all(np.isfinite(h)) or h[3] <= 0:
                    raise RefinementError("invalid homogeneous control after insertion")
                ids[key] = next_id
                created[next_id] = h
                next_id += 1
        return ChartBasis(layout, scales, ids), created

    def _rows(self, u, v, side):
        rows = np.flatnonzero((0.25 < u) & (u < 0.75) & (0.25 < v) & (v < 0.75))
        if not len(rows):
            return
        idx = self.layout.index.locate(u[rows], v[rows], side, self.layout.mesh.domain)
        order = np.argsort(idx, kind="stable")
        for part in np.split(order, np.flatnonzero(np.diff(idx[order])) + 1):
            i = idx[part[0]]
            cell = self.layout.mesh.cells[i]
            selected = rows[part]
            s = (u[selected] - cell.u0) / (cell.u1 - cell.u0)
            t = (v[selected] - cell.v0) / (cell.v1 - cell.v0)
            keys = [k for k in self.layout.support[i] if k in self.ids]
            yield i, keys, selected, s, t

    def _matrix(self, i, keys, du, dv):
        cache = i, du, dv
        if cache not in self._matrices:
            cell = self.layout.mesh.cells[i]
            self._matrices[cache] = extraction(keys, self.scales, cell, du, dv)
        return self._matrices[cache]

    def field_nets(self, i, keys, orders, values, origin, gain):
        """Homogeneous correction nets in chart coordinates for a single LR cell."""
        delta = gain * (np.array([values[self.ids[k]] for k in keys]) - origin)
        for du, dv in orders:
            net = self._matrix(i, keys, du, dv).T @ delta
            yield (du, dv), net.reshape(4 - du, 4 - dv, 4)

    def add_fields(self, fields, u, v, values, order, side, detail):
        origin = detail.blend(values)
        for i, keys, rows, s, t in self._rows(u, v, side):
            bu = [bernstein(s, 3 - d) for d in range(order + 1)]
            bv = [bernstein(t, 3 - d) for d in range(order + 1)]
            for (du, dv), net in self.field_nets(i, keys, fields, values, origin, detail.gain):
                fields[du, dv][rows] += tensor_field(bu[du], bv[dv], net)

    def add_basis(self, weights, u, v, side, detail):
        for i, keys, _, s, t in self._rows(u, v, side):
            b = np.outer(bernstein(s, 3), bernstein(t, 3)).ravel()
            influence = detail.gain * (self._matrix(i, keys, 0, 0) @ b)
            for k, x in zip(keys, influence):
                weights[self.ids[k]] = x
            for k, x in detail.donors.items():
                weights[k] -= x * influence.sum()
