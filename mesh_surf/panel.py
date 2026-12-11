"""A flat, locally refinable rational B-spline control cage on one parameter chart."""

from dataclasses import dataclass, field
from heapq import merge
from operator import index

import numpy as np

from ._bezier import BezierCell, Derivatives, bernstein
from ._lr import Cell, KnotMesh, Layout, Line, extraction, minimum_order, tensor_basis
from ._patch import unit_normal
from ._quad_grid import control_grid


class RefinementError(ValueError):
    """The requested segment cannot introduce independent local controls."""


def _integer(x, name):
    try:
        return index(x)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _knots(n, p, supplied):
    if not 1 <= p < n:
        raise ValueError("each degree must be positive and smaller than its cage dimension")
    if supplied is None:
        k = np.r_[np.zeros(p), np.linspace(0, 1, n - p + 1), np.ones(p)]
    else:
        k = np.asarray(supplied, dtype=float)
    if k.shape != (n + p + 1,) or not np.isfinite(k).all() or np.any(k[1:] < k[:-1]):
        raise ValueError("invalid clamped knot vector")
    x, counts = np.unique(k, return_counts=True)
    if len(x) < 2 or counts[0] != p + 1 or counts[-1] != p + 1 or np.any(counts[1:-1] > p):
        raise ValueError("expected clamped ends and interior multiplicity at most the degree")
    return tuple(k.tolist())


def _nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class SegmentEdit:
    """A snapshot of a proposed edit. IDs and affected cell bounds refer to its result."""

    requested: Line
    actual: Line
    created: tuple
    retired: tuple
    affected_cells: tuple
    deviation_bound: float
    _owner: object = field(repr=False, compare=False)
    _revision: int = field(repr=False, compare=False)
    _state: tuple = field(repr=False, compare=False)
    _roundoff: float = field(repr=False, compare=False)

    def apply(self, *, tolerance=0.0):
        """Commit if the panel is current and the deviation is within tolerance."""
        panel = self._owner
        if panel._revision != self._revision:
            raise ValueError("stale edit plan: the panel has changed")
        tolerance = _nonnegative(tolerance, "tolerance")
        if self.deviation_bound > tolerance + self._roundoff:
            raise ValueError(
                f"deviation bound {self.deviation_bound:.8g} exceeds tolerance {tolerance:g}"
            )
        if self._state:
            panel._install(*self._state)
        return self


class SplinePanel:
    """A rational LR B-spline panel from control_points[u_index, v_index, xyz].

    The default cage is open-clamped and cubic in each direction on [0,1]².
    Supply degree=p or (pu,pv), knots=(ku,kv), and positive weights as needed.
    """

    def __init__(self, control_points, *, degree=3, knots=None, weights=None):
        points = np.array(control_points, dtype=float, copy=True)
        if points.ndim != 3 or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("control_points must be a finite (nu,nv,3) array")
        if np.ndim(degree) == 0:
            degree = (degree, degree)
        pu, pv = degree
        self._degrees = (_integer(pu, "degree"), _integer(pv, "degree"))
        ku, kv = (None, None) if knots is None else knots
        ku = _knots(points.shape[0], self._degrees[0], ku)
        kv = _knots(points.shape[1], self._degrees[1], kv)
        w = np.ones(points.shape[:2]) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != points.shape[:2] or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("weights must be positive, finite and match the cage dimensions")
        self._origin = points[0, 0].copy()
        homogeneous = np.concatenate(((points - self._origin) * w[..., None], w[..., None]), axis=2)
        if not np.isfinite(homogeneous).all():
            raise ValueError("control coordinates exceed floating-point range")
        factors = tensor_basis(ku, kv, self._degrees)
        layout = Layout(KnotMesh.tensor(ku, kv), factors, self._degrees)
        self._next_id = 0
        self._ids = {}
        self._revision = 0
        self._install(layout, dict(zip(factors, homogeneous.reshape(-1, 4))))

    @classmethod
    def from_mesh(cls, vertices, faces, *, corner=None, degree=3, knots=None, weights=None):
        """Import a logically rectangular quad cage and preserve its vertex IDs.

        The chosen corner is the parameter origin. Its face's outgoing edge
        points along +u. By default the lowest numbered corner is used.
        """
        points = np.asarray(vertices, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("vertices must be an (n,3) array")
        grid = control_grid(len(points), faces, corner)
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (len(points),):
                raise ValueError("provide one weight per input vertex")
            weights = weights[grid]
        panel = cls(points[grid], degree=degree, knots=knots, weights=weights)
        panel._ids = dict(zip(panel._ids, map(int, grid.flat)))
        panel._keys = {i: k for k, i in panel._ids.items()}
        return panel

    def _install(self, layout, values, changed=None):
        retained = {}
        if changed is not None:
            for cached in self._cells.values():
                i = layout.cell_ids.get(cached.cell)
                if i is not None and i not in changed:
                    retained[i] = cached
        self._layout = layout
        self._values = values
        ids = {}
        for key in layout.factors:
            if key in self._ids:
                ids[key] = self._ids[key]
            else:
                ids[key] = self._next_id
                self._next_id += 1
        self._ids = ids
        self._keys = {i: k for k, i in ids.items()}
        self._cells = retained
        self._cell_ids = layout.cell_ids
        self._revision += 1

    @property
    def degree(self):
        return self._degrees

    @property
    def domain(self):
        return self._layout.mesh.domain

    @property
    def cells(self):
        return self._layout.mesh.cells

    @property
    def segments(self):
        return tuple(
            Line(d, x, a, b, m)
            for (d, x), pieces in sorted(self._layout.mesh.lines.items())
            for a, b, m in pieces
        )

    @property
    def control_points(self):
        return {
            i: self._origin + self._values[k][:3] / self._values[k][3]
            for i, k in self._keys.items()
        }

    @property
    def weights(self):
        return {i: float(self._values[k][3]) for i, k in self._keys.items()}

    @property
    def control_parameters(self):
        """Greville coordinates for displaying and selecting the flat cage handles."""
        return {i: (np.mean(u[1:-1]), np.mean(v[1:-1])) for i, (u, v) in self._keys.items()}

    def _key(self, control):
        try:
            return self._keys[_integer(control, "control ID")]
        except KeyError as exc:
            raise ValueError(f"unknown or retired control ID {control}") from exc

    def control_knots(self, control):
        """Local u and v knot vectors of an active basis function."""
        return self._key(control)

    def control_support(self, control):
        u, v = self._key(control)
        return Cell(u[0], u[-1], v[0], v[-1])

    def _update(self, key, h):
        if not np.isfinite(h).all():
            raise ValueError("control coordinates exceed floating-point range")
        self._values[key] = h
        for cell in self._layout.incident[key]:
            self._cells.pop(cell, None)
        self._revision += 1

    def set_control_point(self, control, position):
        key = self._key(control)
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("position must be a finite 3-vector")
        w = self._values[key][3]
        self._update(key, np.r_[(position - self._origin) * w, w])

    def set_weight(self, control, weight):
        key = self._key(control)
        w = float(weight)
        if not np.isfinite(w) or w <= 0:
            raise ValueError("weight must be positive and finite")
        h = self._values[key]
        self._update(key, np.r_[(h[:3] / h[3]) * w, w])

    def _cell(self, i):
        if i not in self._cells:
            h = np.array([self._values[k] for k in self._layout.support[i]])
            self._cells[i] = BezierCell(self.cells[i], self.degree, self._layout.matrix(i), h)
        return self._cells[i]

    def _locate(self, u, v, side):
        if side not in ("++", "+-", "-+", "--"):
            raise ValueError("side must specify + or - in each of u,v")
        if len(u) == 1:
            return np.array([self._layout.index.scalar(u[0], v[0], side, self.domain)])
        return self._layout.index.locate(u, v, side, self.domain)

    def _evaluate(self, u, v, side, order):
        u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        shape = u.shape + (3,)
        u, v = u.ravel(), v.ravel()
        ids = self._locate(u, v, side)
        if len(u) == 1:
            values = self._cell(ids[0]).evaluate(u, v, order)
            values[0][:] += self._origin
            return tuple(a.reshape(shape) for a in values)
        result = np.empty(((1, 3, 6)[order], len(u), 3))
        if len(u):
            sort = np.argsort(ids, kind="stable")
            for group in np.split(sort, np.flatnonzero(np.diff(ids[sort])) + 1):
                result[:, group] = self._cell(ids[group[0]]).evaluate(u[group], v[group], order)
        result[0] += self._origin
        return tuple(a.reshape(shape) for a in result)

    def point(self, u, v, *, side="++"):
        """Scalar or broadcast-array evaluation. An interior knot defaults to the plus side."""
        return self._evaluate(u, v, side, 0)[0]

    def derivatives(self, u, v, *, side="++"):
        """Position and first and second partials, in the original knot coordinates."""
        return Derivatives(*self._evaluate(u, v, side, 2))

    def normal(self, u, v, *, side="++"):
        _, du, dv = self._evaluate(u, v, side, 1)
        return unit_normal(du, dv)

    def basis(self, u, v, *, side="++"):
        """Return the nonzero rational influence weights at one location, by control ID."""
        u, v = np.array([float(u)]), np.array([float(v)])
        i = self._locate(u, v, side)[0]
        cell = self.cells[i]
        bu = bernstein((u - cell.u0) / (cell.u1 - cell.u0), self.degree[0])
        bv = bernstein((v - cell.v0) / (cell.v1 - cell.v0), self.degree[1])
        keys = self._layout.support[i]
        values = self._layout.matrix(i) @ np.outer(bu, bv).ravel()
        values *= [self._values[k][3] for k in keys]
        return {self._ids[k]: float(x) for k, x in zip(keys, values / values.sum()) if x != 0}

    def cell_hull(self, cell):
        """Euclidean Bézier control net whose convex hull contains the whole cell."""
        return self._origin + self._cell(self._cell_ids[cell]).hull()

    def plane_candidates(self, normal, offset, *, tolerance=0.0):
        """Cells whose control hull can meet n·x + offset = 0, within model-unit tolerance."""
        n = np.asarray(normal, dtype=float)
        offset = float(offset)
        tolerance = _nonnegative(tolerance, "tolerance")
        if n.shape != (3,) or not np.isfinite(n).all() or not np.any(n) or not np.isfinite(offset):
            raise ValueError("a finite nonzero plane normal and finite offset are required")
        scale = abs(n).max()
        n = n / scale
        offset = offset / scale
        eps = np.finfo(float).eps
        threshold = tolerance * np.linalg.norm(n)
        hits = []
        for cell in self.cells:
            net = self.cell_hull(cell)
            signed = net @ n + offset
            margin = threshold + 16 * eps * (np.max(abs(net) @ abs(n)) + abs(offset))
            if signed.min() <= margin and signed.max() >= -margin:
                hits.append(cell)
        return tuple(hits)

    def _changed_cells(self, layout):
        old = self._layout
        changed_keys = {k for k, scale in layout.factors.items() if old.factors.get(k) != scale}
        changed = []
        for i, cell in enumerate(layout.mesh.cells):
            j = self._cell_ids.get(cell)
            keys = layout.support[i]
            if j is None or changed_keys.intersection(keys) or set(keys) != set(old.support[j]):
                changed.append(i)
        return changed

    def _coarsen(self, layout, changed):
        """Match Bézier ordinates on common cells, fixing all unaffected handles."""
        old = self._layout
        free = [k for k, s in layout.factors.items() if old.factors.get(k) != s]
        columns = {k: j for j, k in enumerate(free)}
        values = {k: self._values[k] for k in layout.factors if k not in columns}
        matrices, rhs, references = [], [], []
        # The mesh keeps simple lines when smoothing; changed cells can also
        # subdivide an old cell if a request crosses segments of different orders.
        cells = [layout.mesh.cells[i] for i in changed]
        anchors = np.array([(c.u0, c.v0) for c in cells])
        parents = self._locate(anchors[:, 0], anchors[:, 1], "++")
        for i, cell, parent in zip(changed, cells, parents):
            old_keys = old.support[parent]
            old_matrix = (
                old.matrix(parent)
                if self.cells[parent] == cell
                else extraction(old_keys, old.factors, cell)
            )
            reference = old_matrix.T @ np.array([self._values[k] for k in old_keys])
            references.append(reference)
            residual = reference.copy()
            block = np.zeros((layout.count, len(free)))
            for key, row in zip(layout.support[i], layout.matrix(i)):
                if key in columns:
                    block[:, columns[key]] = row
                else:
                    residual -= row[:, None] * values[key]
            matrices.append(block)
            rhs.append(residual)
        if free:
            fit, _, rank, _ = np.linalg.lstsq(np.vstack(matrices), np.vstack(rhs), rcond=None)
            if rank != len(free) or not np.isfinite(fit).all() or np.any(fit[:, 3] <= 0):
                raise RefinementError("smoother cage has no usable positive-weight fit")
            values.update(zip(free, fit))

        bound, magnitude = 0.0, 0.0
        for i, before in zip(changed, references):
            after = layout.matrix(i).T @ np.array([values[k] for k in layout.support[i]])
            # For X/W, bound the numerator difference and the denominator change
            # separately. Both weights have positive Bernstein lower bounds.
            scale = np.max(np.linalg.norm(before[:, :3] / before[:, 3:], axis=1))
            difference = after - before
            b = (
                np.max(np.linalg.norm(difference[:, :3], axis=1))
                + scale * np.max(np.abs(difference[:, 3]))
            ) / np.min(after[:, 3])
            bound = max(bound, b)
            magnitude = max(magnitude, scale)
        return values, bound, 128 * np.finfo(float).eps * magnitude

    def _refine(self, mesh, line):
        old = self._layout
        factors = old.factors.copy()
        values = self._values.copy()
        pieces = mesh.lines[line.axis, line.value]
        split = {}
        for key in old.factors:
            k = key[line.axis]
            other = key[1 - line.axis]
            if (
                k[0] < line.value < k[-1]
                and other[0] < line.end
                and line.start < other[-1]
                and minimum_order(pieces, other[0], other[-1]) > k.count(line.value)
            ):
                gamma = factors.pop(key)
                split[key] = np.r_[gamma, gamma * values.pop(key)]
        for key, payload in mesh.split(split).items():
            if key in values:
                gamma = factors[key]
                payload += np.r_[gamma, gamma * values[key]]
            factors[key] = payload[0]
            values[key] = payload[1:] / payload[0]
        return factors, values

    def _make_plan(self, requested, actual):
        old = self._layout
        mesh, smooth = old.mesh.edit(actual)
        if mesh is old.mesh:
            return SegmentEdit(requested, actual, (), (), (), 0.0, self, self._revision, (), 0.0)
        if smooth:
            factors = mesh.basis(self.degree)
        else:
            factors, values = self._refine(mesh, actual)
        if factors == old.factors:
            raise RefinementError("segment is too short to change any basis function")
        layout = Layout(mesh, factors, self.degree, previous=old)
        if layout.peak > layout.count:
            raise RefinementError(
                f"edit needs {layout.peak} active controls on a cell "
                f"(limit {layout.count}); try a longer simple segment"
            )
        if any(len(keys) != layout.count for keys in layout.support):
            raise RefinementError("the segment would create an incomplete local basis")
        changed = self._changed_cells(layout)
        bound = roundoff = 0.0
        if smooth:
            values, bound, roundoff = self._coarsen(layout, changed)
        added = len(factors.keys() - old.factors.keys())
        created = tuple(range(self._next_id, self._next_id + added))
        retired = tuple(sorted(self._ids[k] for k in old.factors.keys() - factors.keys()))
        return SegmentEdit(
            requested,
            actual,
            created,
            retired,
            tuple(mesh.cells[i] for i in changed),
            bound,
            self,
            self._revision,
            (layout, values, frozenset(changed)),
            roundoff,
        )

    def plan_segment(self, axis, value, start, end, *, continuity=None, extend=False):
        """Preview a knot segment at constant u or v and its transverse span.

        continuity is the requested C order. The default is degree minus one.
        extend=True searches longer simple segments for an admissible insertion.
        """
        if axis not in ("u", "v"):
            raise ValueError("axis must be 'u' or 'v'")
        d = int(axis == "v")
        x, lo, hi = map(float, (value, start, end))
        a, b = self.domain.span(d)
        c, e = self.domain.span(1 - d)
        if not (a < x < b and c <= lo < hi <= e):
            raise ValueError("segment must be interior and have a positive in-domain span")
        p = self.degree[d]
        order = p - 1 if continuity is None else _integer(continuity, "continuity")
        if not 0 <= order < p:
            raise ValueError(f"continuity must be between 0 and {p - 1} on this axis")
        line = Line(d, x, lo, hi, p - order)
        if not extend:
            return self._make_plan(line, line)
        mesh = self._layout.mesh
        if line.multiplicity != 1 or any(m > 1 for _, _, m in mesh.lines.get((d, x), ())):
            raise ValueError("automatic extension is available only for simple refinement lines")
        endpoints = [
            y
            for y in mesh.coordinates[1 - d]
            if any(a <= x <= b for a, b, _ in mesh.lines[1 - d, y])
        ]
        left = sorted({lo, *(y for y in endpoints if y < lo)}, reverse=True)
        right = sorted({hi, *(y for y in endpoints if y > hi)})

        # Merge increasing-length candidates lazily. A short successful edit
        # does not allocate all endpoint pairs on a large panel.
        def extensions(a):
            return ((b - a, a, b) for b in right)

        for _, a, b in merge(*(extensions(a) for a in left)):
            if a not in endpoints or b not in endpoints:
                continue
            try:
                return self._make_plan(line, Line(d, x, a, b, 1))
            except RefinementError:
                continue
        raise RefinementError("no admissible extension found for this segment")

    def edit_segment(
        self, axis, value, start, end, *, continuity=None, extend=False, tolerance=0.0
    ):
        """Plan and apply a shape-preserving edit, or a fit within a supplied tolerance."""
        plan = self.plan_segment(axis, value, start, end, continuity=continuity, extend=extend)
        return plan.apply(tolerance=tolerance)
