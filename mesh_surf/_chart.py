"""Replace one compact face profile by its locally refined cubic basis."""

from itertools import pairwise
from operator import index
from typing import NamedTuple

import numpy as np

from ._bezier import bernstein, indexed_field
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
        self._by_id = {handle: key for key, handle in ids.items()}
        self._nets = {}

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

    def _blocks(self, u, v, side):
        """Gather central samples once, including one-sided knot choices."""
        rows = np.flatnonzero((0.25 < u) & (u < 0.75) & (0.25 < v) & (v < 0.75))
        # At most 131072 gathered bicubic coefficients per field.
        for start in range(0, len(rows), 8192):
            selected = rows[start : start + 8192]
            x, y = u[selected], v[selected]
            idx = self.layout.index.locate(x, y, side, self.layout.mesh.domain)
            runs = None
            if len(idx) == 1:
                cells, inv = idx, None
                a, b, c, d = self.layout.mesh.cells[idx[0]]
            else:
                cells, inv = np.unique(idx, return_inverse=True)
                if len(cells) > 1 and len(idx) >= 128 * len(cells):
                    # Keep the shared basis evaluation but contract each
                    # dense run against one fixed net, avoiding a gather.
                    order = np.argsort(inv, kind="stable")
                    selected, x, y, inv = selected[order], x[order], y[order], inv[order]
                    cuts = np.r_[0, np.flatnonzero(np.diff(inv)) + 1, len(inv)]
                    runs = [slice(a, b) for a, b in pairwise(cuts)]
                a, b, c, d = np.asarray([self.layout.mesh.cells[i] for i in cells])[inv].T
            yield cells, inv, runs, selected, (x - a) / (b - a), (y - c) / (d - c)

    def _keys(self, i):
        return [k for k in self.layout.support[i] if k in self.ids]

    def _matrix(self, i, keys, du, dv):
        cache = i, du, dv
        if cache not in self._matrices:
            cell = self.layout.mesh.cells[i]
            self._matrices[cache] = extraction(keys, self.scales, cell, du, dv)
        return self._matrices[cache]

    def invalidate(self, control, donors):
        """A donor changes the reference blend throughout this chart."""
        if control in donors:
            self._nets.clear()
        elif control in self._by_id:
            for i in self.layout.incident(self._by_id[control]):
                self._nets.pop(i, None)

    def field_nets(self, i, orders, values, origin, gain):
        """Reuse current corrections for evaluation and spatial bounds."""
        if i not in self._nets:
            self._nets[i] = {}
        cached = self._nets[i]
        delta = None
        for du, dv in orders:
            key = du, dv
            if key not in cached:
                if delta is None:
                    keys = self._keys(i)
                    delta = gain * (np.array([values[self.ids[k]] for k in keys]) - origin)
                net = self._matrix(i, keys, du, dv).T @ delta
                cached[key] = net.reshape(4 - du, 4 - dv, 4)
                cached[key].setflags(write=False)
            yield key, cached[key]

    def add_fields(self, fields, u, v, values, order, side, detail):
        origin = detail.blend(values)
        for cells, inv, runs, rows, s, t in self._blocks(u, v, side):
            bu = [bernstein(s, 3 - d) for d in range(order + 1)]
            bv = [bernstein(t, 3 - d) for d in range(order + 1)]
            nets = {ij: [] for ij in fields}
            for i in cells:
                for ij, net in self.field_nets(i, fields, values, origin, detail.gain):
                    nets[ij].append(net)
            for (du, dv), group in nets.items():
                fields[du, dv][rows] += indexed_field(bu[du], bv[dv], group, inv, runs)

    def add_basis(self, weights, u, v, side, detail):
        for (i,), _, _, _, s, t in self._blocks(u, v, side):
            keys = self._keys(i)
            b = np.outer(bernstein(s, 3), bernstein(t, 3)).ravel()
            influence = detail.gain * (self._matrix(i, keys, 0, 0) @ b)
            for k, x in zip(keys, influence):
                weights[self.ids[k]] = x
            for k, x in detail.donors.items():
                weights[k] -= x * influence.sum()
