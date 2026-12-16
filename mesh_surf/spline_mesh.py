"""A single rational control basis over connected quad charts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from operator import index

import numpy as np

from ._basis_jet import mesh_jet
from ._bezier import Derivatives, SurfaceFrame, TangentFrame, bernstein, rational_jet
from ._chart import ChartBasis
from ._chart_coarsen import chart_error, fit_center, fit_chart
from ._chart_edit import ChartEditPlan
from ._corner import add_transformed, detail_coordinates
from ._curvature import principal_curvatures, shape_operator
from ._detail import Detail, Window, fields_for
from ._diagnostics import diagnostics
from ._fan import CORNERS, extract, quadrangulate
from ._lr import Line, RefinementError, extensions
from ._mesh import Revision, Topology, edge, valid_id
from ._patch import unit_normal
from ._regions import check_chart
from ._support import mesh_windows


def _edge_directions(net, h, key, details, x, y, du, dv):
    """Factor out the first and second powers along a tiny cubic spoke."""
    corner = CORNERS[key[1]]
    for axis, (t, transverse) in enumerate(((x, y), (y, x))):
        if corner[axis]:
            # At 1 the nearest representable nonzero gap already suffices.
            continue
        other = corner[1 - axis]
        mask = (t > 0) & (t < 1e-145) & (transverse == other)
        if not mask.any():
            continue
        # Inside a vertex handle's constant core, the homogeneous
        # position changes but the derivative nets stay the same.
        for detail in details:
            window = detail.windows[key]
            if detail.lr is not None or max(window.distances(*corner)) > 1:
                # The central LR support and distant profiles miss this spoke.
                continue
            if window.anchor != corner or window.sharp_axis is not None:
                mask[:] = False
                break
            mask &= t * abs(window.scales[axis]) < 4.0 ** (-len(detail.handles))
        if not mask.any():
            continue
        s = 2 * t[mask, None]
        point = h[mask, :3] / h[mask, 3:]
        for j, out in enumerate((du, dv)):
            edge = net[1 - j, j].swapaxes(0, axis)[:, -other]
            # The repeated 2x2 block zeros the first control of the
            # along-edge derivative and the first two of its transverse.
            z = (2 if j == axis else 3) * (1 - s) * edge[-2] + s * edge[-1]
            out[mask] = z[:, :3] - point * z[:, 3:]


@dataclass(frozen=True)
class CubicPole:
    """One built-in chart singularity at an input vertex or triangle center.

    Each site is a (chart, u, v) tuple in ascending chart order. The
    index refers to an original vertex or face, never a virtual control.
    """

    kind: str
    index: int
    sites: tuple[tuple[int, int, int], ...]

    @property
    def valence(self):
        return len(self.sites)


class SplineMesh:
    """An approximating, rational control cage with local chart coordinates.

    Quad cages have one unit chart per input face. When triangles occur, all
    faces use one unit chart per corner. Use charts(face) to obtain chart IDs.
    The first two chart coordinates point along the outgoing and incoming
    edges at the first corner, respectively.

    The default cubic rule keeps the original D-patch shape. With
    corner_rule="regular", irregular interior corners use quintic sectors
    with a shared tangent plane and nonzero tangents for nondegenerate cages.
    With corner_rule="g2", degree-nine sectors also match the second
    fundamental form at smooth seams. These choices change the initial shape.
    """

    def __init__(self, vertices, faces, *, weights=None, corner_rule="cubic"):
        if corner_rule not in ("cubic", "regular", "g2"):
            raise ValueError("corner_rule must be 'cubic', 'regular' or 'g2'")
        self._revision = Revision()
        self._corner_rule = corner_rule
        p = np.asarray(vertices, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("vertices must be a finite (n,3) array")
        try:
            faces = [tuple(index(i) for i in f) for f in faces]
        except TypeError as exc:
            raise ValueError("face indices must be integers") from exc
        self._base = Topology(len(p), faces, validate=True)
        w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (len(p),) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("provide a finite positive weight for each control")
        self._origin = np.clip(np.zeros(3), p.min(axis=0), p.max(axis=0))
        h = np.column_stack(((p - self._origin) * w[:, None], w))
        if not np.isfinite(h).all():
            raise ValueError("control coordinates exceed floating-point range")
        self._values = dict(enumerate(h))
        self._next = len(p)
        self._topology, stencils, self._charts = quadrangulate(self._base)
        self._cells = {}
        self._nets = {}
        self._incident = defaultdict(list)
        self._singular = set()
        self._regular = {}
        for chart, cell, ids, matrix in extract(self._topology, stencils, rule=corner_rule):
            corner = CORNERS.index((2 * cell.u0, 2 * cell.v0))
            key = (chart, corner)
            self._cells[key] = ids, matrix
            for v in ids:
                self._incident[v].append(key)
            v = self._topology.faces[chart][corner]
            if len(self._topology.vertex_faces[v]) != 4 and not self._topology.sharp_neighbors[v]:
                if corner_rule != "cubic":
                    self._regular[key] = np.cos(2 * np.pi / len(self._topology.vertex_faces[v]))
                else:
                    self._singular.add(key)
        self._details = {}
        self._in_cell = defaultdict(list)

    @property
    def corner_rule(self):
        """The construction selected at initialization, 'cubic', 'regular' or 'g2'."""
        return self._corner_rule

    @property
    def poles(self):
        """Group singular cubic chart corners by their intrinsic cage site."""
        sites = defaultdict(list)
        for f, k in sorted(self._singular):
            sites[self._topology.faces[f][k]].append((int(f), *CORNERS[k]))
        # Virtual edge midpoints are regular or on a boundary.
        return tuple(
            CubicPole(
                "vertex" if v < self._base.size else "face",
                v if v < self._base.size else v - self._base.face_point_id(0),
                tuple(sites[v]),
            )
            for v in sorted(sites)
        )

    @property
    def faces(self):
        return self._base.faces

    def charts(self, face):
        """Chart IDs in input corner order, or a single ID on all-quad cages."""
        return self._charts[valid_id(face, len(self.faces), "face")]

    @property
    def control_points(self):
        return {i: self._origin + h[:3] / h[3] for i, h in self._values.items()}

    @property
    def weights(self):
        return {i: float(h[3]) for i, h in self._values.items()}

    def _control(self, control):
        i = valid_id(control, self._next, "control")
        if i not in self._values:
            raise ValueError("retired control ID")
        return i

    def control_charts(self, control):
        """Conservative support of a control, including shared seams."""
        i = self._control(control)
        return tuple(sorted({f for f, _ in self._incident[i]}))

    def control_windows(self, control):
        """Snapshot of closed chart rectangles covering one control's influence.

        A point inside a rectangle can still have zero basis value.
        Query again after changing refinement or creases.
        """
        return mesh_windows(self, (self._control(control),))

    def chart_hull(self, chart):
        """Control points whose convex hull bounds this entire chart."""
        f = valid_id(chart, len(self._topology.faces), "chart")
        h = np.array([self._values[i] for i in sorted(self._chart_controls(f))])
        return self._origin + h[:, :3] / h[:, 3:]

    def _chart_controls(self, f):
        ids = set()
        for k in range(4):
            ids.update(self._cells[f, k][0])
            for detail in self._in_cell.get((f, k), ()):
                ids.update(detail.handles)
        return ids

    def _update(self, i, h):
        if not np.isfinite(h).all():
            raise ValueError("control coordinates exceed floating-point range")
        self._values[i] = h
        self._revision = self._revision.advance()
        # Refined face fields depend on their own handles and on a
        # weighted blend of the original cage. Visit each basis once.
        seen = set()
        for key in self._incident[i]:
            if i < self._base.size:
                self._nets.pop(key, None)
            for detail in self._in_cell.get(key, ()):
                if detail.lr is not None and detail.lr not in seen:
                    detail.lr.invalidate(i, detail.donors)
                    seen.add(detail.lr)

    def set_control_point(self, control, position):
        i = self._control(control)
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("position must be a finite 3-vector")
        w = self._values[i][3]
        self._update(i, np.r_[(p - self._origin) * w, w])

    def set_weight(self, control, weight):
        i = self._control(control)
        w = float(weight)
        if not np.isfinite(w) or w <= 0:
            raise ValueError("weight must be positive and finite")
        h = self._values[i]
        self._update(i, np.r_[(h[:3] / h[3]) * w, w])

    def _net(self, key):
        if key not in self._nets:
            ids, matrix = self._cells[key]
            h = np.array([self._values[k] for k in ids])
            base = matrix @ h
            nets = {(0, 0): base}
            for i, j in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
                if i:
                    nets[i, j] = np.diff(nets[i - 1, j], axis=0) * (2 * (len(base) - i))
                else:
                    nets[i, j] = np.diff(nets[i, j - 1], axis=1) * (2 * (len(base) - j))
            self._nets[key] = nets
        return self._nets[key]

    def _locate(self, chart, u, v, side):
        chart = valid_id(chart, len(self._topology.faces), "chart")
        if side not in ("++", "+-", "-+", "--"):
            raise ValueError("side must specify + or - in each of u,v")
        u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        shape = u.shape + (3,)
        u, v = u.ravel(), v.ravel()
        if not np.all((0 <= u) & (u <= 1) & (0 <= v) & (v <= 1)):
            raise ValueError("chart coordinates must lie in the unit square")
        right = u >= 0.5 if side[0] == "+" else u > 0.5
        top = v >= 0.5 if side[1] == "+" else v > 0.5
        return chart, u, v, shape, np.where(top, 3 - right, right)

    def _add_details(self, key, fields, u, v, order, side):
        mapped = None
        for detail in self._in_cell.get(key, ()):
            window = detail.windows[key]
            if key in self._regular and window.sharp_axis is None:
                if mapped is None:
                    x, y, first, second = detail_coordinates(
                        u,
                        v,
                        CORNERS[key[1]],
                        self._regular[key],
                        order,
                        g2=self._corner_rule == "g2",
                    )
                    mapped = {ij: np.zeros_like(field) for ij, field in fields.items()}
                detail.add_fields(mapped, window, x, y, self._values, order, side)
            else:
                detail.add_fields(fields, window, u, v, self._values, order, side)
        if mapped is not None:
            add_transformed(fields, mapped, first, second)

    def _evaluate(self, chart, u, v, side, order, *, local=False, output="jet"):
        origin = 0.0 if local else self._origin
        chart, u, v, shape, quadrant = self._locate(chart, u, v, side)
        count = {"jet": (1, 3, 6)[order], "frame": 4, "tangent": 4, "orientation": 2, "normal": 1}[
            output
        ]
        if output == "tangent":
            poles = np.empty(len(u), bool)
        result = np.empty((count, len(u), 3))
        for k, (a, b) in enumerate(CORNERS):
            rows = np.flatnonzero(quadrant == k)
            if not len(rows):
                continue
            key = chart, k
            x, y = u[rows], v[rows]
            center = (x == a) & (y == b) if key in self._singular else np.zeros(len(rows), bool)
            degree = 2 if output != "jet" and center.any() else order
            fields = fields_for(self._net(key), 2 * x - a, 2 * y - b, degree)
            self._add_details(key, fields, x, y, degree, side)
            jet = rational_jet(lambda i, j, fields=fields: fields[i, j], degree, origin)
            if center.any() and degree:
                jet[1][center] = jet[2][center] = 0
                if degree == 2:
                    jet[4][center] = 0
            if output != "jet":
                if output == "frame":
                    # Preserve the true partials before substituting spoke
                    # vectors for the limiting normal at singular vertices.
                    result[:3, rows] = jet[:3]
                du, dv = jet[1:3]
                if center.any():
                    # The D-patch has a singular chart. Leading spoke vectors
                    # come from the second derivatives, oriented into the chart.
                    du[center] = (1 - 2 * a) * jet[3][center]
                    dv[center] = (1 - 2 * b) * jet[5][center]
                if output == "orientation":
                    # Motion increments may be zero. No unit normal needed.
                    result[:, rows] = du, dv
                    continue
                if output == "tangent":
                    result[:3, rows] = jet[:3]
                    poles[rows] = center
                if key in self._singular:
                    _edge_directions(
                        self._net(key), fields[0, 0], key, self._in_cell.get(key, ()), x, y, du, dv
                    )
                result[-1, rows] = unit_normal(du, dv)
            else:
                result[:, rows] = jet
        values = tuple(t.reshape(shape) for t in result)
        return (*values, poles.reshape(shape[:-1])) if output == "tangent" else values

    def point(self, chart, u, v, *, side="++"):
        return self._evaluate(chart, u, v, side, 0)[0]

    def normal(self, chart, u, v, *, side="++"):
        return self._evaluate(chart, u, v, side, 1, output="normal")[0]

    def frame(self, chart, u, v, *, side="++"):
        """Evaluate position, both chart tangents and the unit normal together.

        At an irregular cubic corner retain zero chart partials and use
        the same limiting normal as normal(). Undefined normals raise ValueError.
        """
        return SurfaceFrame(*self._evaluate(chart, u, v, side, 1, output="frame"))

    def tangent_frame(self, chart, u, v, *, side="++"):
        """Evaluate the tangent plane including oriented spokes at cubic poles."""
        return TangentFrame(*self._evaluate(chart, u, v, side, 1, output="tangent"))

    def derivatives(self, chart, u, v, *, side="++"):
        """Return position and five partials in the selected unit chart."""
        return Derivatives(*self._evaluate(chart, u, v, side, 2))

    def diagnostics(self, chart, u, v, *, offset=0.0, reference_normal=None, side="++"):
        """Report tangent rank, orientation and signed focal limits at each site.

        Positive offset follows the oriented normal. A supplied reference
        direction is compared with the normal at each regular sample.
        """
        return diagnostics(self.derivatives(chart, u, v, side=side), offset, reference_normal)

    def check_region(self, chart, *, offset=0.0, reference_normal=None, max_depth=6):
        """Bound local regularity and the path to an offset on this chart.

        Optionally require positive projection on one reference normal.
        Unresolved boxes and witnessed issues both prevent a clear result.
        Global intersections and joins between one-sided offsets are outside this check.
        """
        chart = valid_id(chart, len(self._topology.faces), "chart")
        return check_chart(self, chart, offset, reference_normal, max_depth)

    def shape_operator(self, chart, u, v, *, side="++"):
        """Symmetric 3x3 curvature operator in model coordinates per sample.

        For a unit tangent d, d @ S @ d is signed normal curvature. The
        operator annihilates the normal. Singular tangent frames raise ValueError.
        """
        return shape_operator(self.derivatives(chart, u, v, side=side))

    def principal_curvatures(self, chart, u, v, *, side="++"):
        """Sorted signed curvatures in inverse model units, positive toward the normal.

        The last array dimension has length two. A rank-deficient tangent
        frame raises ValueError. Select the one-sided jet with side.
        """
        return principal_curvatures(self.derivatives(chart, u, v, side=side))

    def basis(self, chart, u, v, *, side="++"):
        """Nonzero rational control influences at one parameter pair."""
        chart, u, v, _, q = self._locate(chart, float(u), float(v), side)
        key = chart, q[0]
        a, b = CORNERS[q[0]]
        ids, matrix = self._cells[key]
        degree = len(matrix) - 1
        w = np.einsum(
            "i,j,ijk->k", bernstein(2 * u - a, degree)[0], bernstein(2 * v - b, degree)[0], matrix
        )
        weights = dict(zip(ids, w))
        mapped = None
        for detail in self._in_cell.get(key, ()):
            window = detail.windows[key]
            if key in self._regular and window.sharp_axis is None:
                if mapped is None:
                    mapped = detail_coordinates(
                        u, v, (a, b), self._regular[key], g2=self._corner_rule == "g2"
                    )
                x, y = mapped[:2]
            else:
                x, y = u, v
            detail.add_basis(weights, window, x[0], y[0], side)
        weighted = {i: x * self._values[i][3] for i, x in weights.items() if x}
        total = sum(weighted.values())
        return {i: float(x / total) for i, x in weighted.items()}

    def basis_derivatives(self, chart, u, v, *, side="++"):
        """Rational influence derivatives, including active compact and shared IDs."""
        return mesh_jet(self, chart, u, v, side)

    def _vertex_windows(self, vertex):
        return {
            (f, self._topology.faces[f].index(vertex)): CORNERS[
                self._topology.faces[f].index(vertex)
            ]
            for f in self._topology.vertex_faces[vertex]
        }

    @staticmethod
    def _windows(anchors):
        windows = {}
        for key, (x, y) in anchors.items():
            u, v = CORNERS[key[1]]
            scales = (4 if x == u / 2 else -4, 4 if y == v / 2 else -4)
            windows[key] = Window((x, y), scales)
        return windows

    def _insert(self, site, anchors):
        detail = self._details.get(site)
        if detail is None:
            return self._activate(site, self._windows(anchors))
        if detail.lr is not None:
            raise RefinementError("use insert_segment on this locally refined chart")
        # Each nested radius is one quarter of its predecessor. Require a
        # distinct representable transition in every incident chart.
        size = 4.0 ** (-len(detail.handles) - 2)
        if size < 1 / np.sqrt(np.finfo(float).max) or any(
            x + size / s == x for w in detail.windows.values() for x, s in zip(w.anchor, w.scales)
        ):
            raise RefinementError("detail is smaller than chart parameter precision")
        i = self._next
        self._values[i] = self._values[detail.handles[-1]].copy()
        detail.handles.append(i)
        self._revision = self._revision.advance()
        self._incident[i] = list(detail.windows)
        self._next += 1
        return i

    def _activate(self, site, windows):
        i = self._next
        detail = Detail(self._cells, windows, i)
        self._update(i, detail.blend(self._values))
        self._details[site] = detail
        self._incident[i] = list(windows)
        for key in windows:
            self._in_cell[key].append(detail)
        self._next += 1
        return i

    def insert_vertex_point(self, vertex):
        """Add an independent detail handle centered at a cage vertex."""
        v = valid_id(vertex, self._base.size, "vertex")
        return self._insert(("vertex", v), self._vertex_windows(v))

    def insert_face_point(self, face):
        """Add a handle at an original face center, including triangles."""
        f = valid_id(face, len(self.faces), "face")
        if self._base is self._topology:
            anchors = {(f, k): (0.5, 0.5) for k in range(4)}
        else:
            anchors = self._vertex_windows(self._base.face_point_id(f))
        return self._insert(("face", f), anchors)

    def _chart_detail(self, chart):
        f = valid_id(chart, len(self._topology.faces), "chart")
        return self._details.get(("face" if self._base is self._topology else "chart", f))

    def _chart_basis(self, chart):
        detail = self._chart_detail(chart)
        return detail.lr if detail else None

    def chart_segments(self, chart):
        """Interior knot intervals of the active compact cubic detail."""
        lr = self._chart_basis(chart)
        if lr is None:
            return ()
        return tuple(
            Line(d, x, a, b, m)
            for (d, x), pieces in sorted(lr.layout.mesh.lines.items())
            if 0.25 < x < 0.75
            for a, b, m in pieces
        )

    def chart_knots(self, chart):
        """Snapshot the two local knot vectors for each compact detail ID."""
        lr = self._chart_basis(chart)
        return {} if lr is None else {i: key for key, i in lr.ids.items()}

    def insert_segment(self, chart, axis, value, start=0.25, end=0.75, *, continuity=2):
        """Insert a cubic LR segment in the central half of a unit chart.

        The first call replaces a single central detail, if present, with
        its LR expansion. Other controls, seams and chart coordinates survive.
        """
        return self._plan_segment(chart, axis, value, start, end, continuity, False).apply()

    def edit_segment(
        self, chart, axis, value, start=0.25, end=0.75, *, continuity=2, tolerance=0.0
    ):
        """Set chart detail continuity subject to a model-space displacement budget."""
        return self.plan_segment(chart, axis, value, start, end, continuity=continuity).apply(
            tolerance=tolerance
        )

    def plan_insertion(self, chart, u, v, *, axis="u"):
        """Find the shortest admissible simple local split through a chart site."""
        if axis not in ("u", "v"):
            raise ValueError("axis must be 'u' or 'v'")
        u, v = float(u), float(v)
        if not (0.25 < u < 0.75 and 0.25 < v < 0.75):
            raise ValueError("cursor must be inside the central half of the chart")
        basis = self._chart_basis(chart) or ChartBasis.initial()
        d = int(axis == "v")
        x, across = (u, v) if d == 0 else (v, u)
        layout = basis.layout
        mesh = layout.mesh
        if any(a <= across <= b for a, b, _ in mesh.lines.get((d, x), ())):
            raise RefinementError("cursor is on a knot in this direction")
        cell = mesh.cells[layout.index.scalar(u, v, "++", mesh.domain)]
        request = Line(d, x, *cell.span(1 - d), 1)
        for a, b in extensions(mesh, request, across):
            try:
                plan = self.plan_segment(chart, axis, x, a, b)
            except RefinementError:
                continue
            return replace(plan, requested=request)
        raise RefinementError("no admissible extension found for this chart site")

    def plan_segment(self, chart, axis, value, start=0.25, end=0.75, *, continuity=2):
        """Preview activation or a change in compact detail continuity."""
        return self._plan_segment(chart, axis, value, start, end, continuity, True)

    def _plan_segment(self, chart, axis, value, start, end, continuity, allow_smoothing):
        line = ChartBasis.line(axis, value, start, end, continuity)
        f = valid_id(chart, len(self._topology.faces), "chart")
        site = ("face" if self._base is self._topology else "chart", f)
        detail = self._details.get(site)
        if detail is None:
            windows = self._windows({(f, k): (0.5, 0.5) for k in range(4)})
            detail = Detail(self._cells, windows, self._next)
            seed = detail.blend(self._values)
            previous = set()
        else:
            if detail.lr is None and len(detail.handles) > 1:
                raise RefinementError("nested central handles already occupy this chart")
            seed = self._values[detail.handles[0]]
            previous = set(detail.handles)
        lr = detail.lr or ChartBasis.initial()
        if not line.multiplicity and (not allow_smoothing or not lr.ids):
            raise RefinementError("removal requires an active chart and edit_segment")
        mesh, smooth = lr.layout.mesh.edit(line)
        bound = required = 0.0
        if smooth:
            if not allow_smoothing:
                raise RefinementError("chart insertion can only increase multiplicity")
            candidate, created = fit_chart(lr, mesh, line, self._values, self._next)
            bound, required = chart_error(
                detail, candidate, created, self._values, self._chart_controls(f)
            )
        else:
            candidate, created = lr.insert(line, mesh, self._values, self._next, seed)
        retired = tuple(sorted(previous - set(candidate.ids.values())))
        state = () if candidate is detail.lr else (site, detail, candidate, created, retired)
        return ChartEditPlan(
            f, line, line, tuple(created), retired, bound, self, self._revision, state, required
        )

    def plan_chart_collapse(self, chart):
        """Fit one central handle in place of the active cubic detail."""
        f = valid_id(chart, len(self._topology.faces), "chart")
        site = ("face" if self._base is self._topology else "chart", f)
        detail = self._details.get(site)
        if detail is None or detail.lr is None:
            raise RefinementError("collapse requires an active compact chart")
        created = fit_center(detail, self._values, self._next)
        bound, required = chart_error(detail, None, created, self._values, self._chart_controls(f))
        retired = tuple(sorted(detail.handles))
        state = (site, detail, None, created, retired)
        return ChartEditPlan(
            f, None, None, tuple(created), retired, bound, self, self._revision, state, required
        )

    def _apply_chart(self, site, detail, candidate, created, retired):
        if site not in self._details:
            self._details[site] = detail
            for key in detail.windows:
                self._in_cell[key].append(detail)
        for i in retired:
            del self._values[i], self._incident[i]
        self._values.update(created)
        for i in created:
            self._incident[i] = list(detail.windows)
        self._next += len(created)
        detail.handles = list(created) if candidate is None else list(candidate.ids.values())
        detail.lr = candidate
        self._revision = self._revision.advance()

    def _edge(self, a, b):
        t = self._base
        pair = edge(valid_id(a, t.size, "vertex"), valid_id(b, t.size, "vertex"))
        if pair not in t.edges:
            raise ValueError("expected an input cage edge")
        return t.edges[pair]

    def _edge_windows(self, eid):
        """Map one original edge into each oriented incident chart."""
        t = self._base
        for f in t.edge_faces[eid]:
            j = t.face_edges[f].index(eid)
            for k in (j, (j + 1) % len(t.faces[f])):
                if self._base is self._topology:
                    chart = f
                    a, b = CORNERS[j], CORNERS[(j + 1) % 4]
                    anchor = tuple((x + y) / 2 for x, y in zip(a, b))
                    normal = int(a[1] == b[1])
                    yield (chart, k), anchor, normal
                else:
                    chart = self._charts[f][k]
                    anchor = (1, 0) if k == j else (0, 1)
                    normal = int(k == j)
                    for i in (0, 1 if k == j else 3):
                        yield (chart, i), anchor, normal

    def insert_edge_point(self, a, b):
        """Add a shared smooth detail at the midpoint of an input edge."""
        e = self._edge(a, b)
        if self._base is self._topology:
            anchors = {key: anchor for key, anchor, _ in self._edge_windows(e)}
        else:
            anchors = self._vertex_windows(self._base.size + e)
        return self._insert(("edge", e), anchors)

    def is_creased(self, a, b):
        e = self._edge(a, b)
        return e in self._base.sharp or ("crease", e) in self._details

    def set_crease(self, a, b, sharp=True, *, tolerance=0.0):
        """Enable a C0 edge and return its new handle, or remove it within tolerance."""
        e = self._edge(a, b)
        if e in self._base.sharp:
            raise ValueError("open boundaries have only one side")
        site = ("crease", e)
        detail = self._details.get(site)
        if not sharp:
            if detail:
                self._remove_crease(site, detail, tolerance)
            return None
        if detail:
            return detail.handles[0]
        windows = {}
        for key, anchor, axis in self._edge_windows(e):
            # Distance from the edge midpoint along the edge and inward.
            center = [(a + 0.5) * 0.5 for a in CORNERS[key[1]]]
            scales = [2 if x > y else -2 for x, y in zip(center, anchor)]
            if self._base is not self._topology:
                scales[1 - axis] *= 0.5
            windows[key] = Window(anchor, tuple(scales), axis)
        return self._activate(site, windows)

    def crease_removal_bound(self, a, b):
        """Upper bound on displacement in model units when restoring a smooth edge."""
        detail = self._details.get(("crease", self._edge(a, b)))
        return 0.0 if detail is None else self._bound(detail)

    def _bound(self, detail):
        i = detail.handles[0]
        delta = detail.gain * (self._values[i] - detail.blend(self._values))
        ids = {k for key in detail.windows for k in self._cells[key][0]}
        for key in detail.windows:
            for other in self._in_cell[key]:
                ids.update(other.handles)
        h = np.array([self._values[k] for k in ids])
        radius = np.hypot.reduce(h[:, :3] / h[:, 3:], axis=1).max()
        return float((np.hypot.reduce(delta[:3]) + abs(delta[3]) * radius) / h[:, 3].min())

    def _remove_crease(self, site, detail, tolerance):
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("expected a finite nonnegative tolerance")
        bound = self._bound(detail)
        i = detail.handles[0]
        if not np.isfinite(bound) or bound > tolerance:
            raise RefinementError(
                f"crease removal bound {bound:.8g} exceeds tolerance {tolerance:g}"
            )
        for key in detail.windows:
            self._in_cell[key].remove(detail)
        del self._details[site], self._values[i], self._incident[i]
        self._revision = self._revision.advance()
