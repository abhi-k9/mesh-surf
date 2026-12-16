"""Pair the directed trim boundaries of two views of one intersection graph."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from ._creases import canonical_edges, conform
from ._intersect import Contact
from ._paired import (
    SyncFailure,
    TrimSyncIssue,
    chord_errors,
    measure,
    refine_graph,
    samples,
)
from ._partition import surface_regions
from ._patch import UndefinedNormal
from ._seam_bounds import SeamBounds
from ._spatial import common_frame, count
from ._tessellate import (
    Constraints,
    TrimMesh,
    _coarse,
    _groups,
    _refine,
    check_angle,
    check_options,
    check_poles,
)
from ._trace import _positive
from ._triangle_split import TriangleLimit, _edges
from ._triangulate import TriangulationError
from ._trim import TrimmedSurface


@dataclass(frozen=True)
class TrimSeam:
    """One synchronized edge in graph order, with separate chart-pair spans.

    The last vertex repeats the first on a closed edge. The two flags say
    whether each face walks the boundary in graph order. max_gap includes
    probes between consecutive vertices. vertex_gap checks the vertices alone.
    max_chord_error measures both traces against the stored straight edges.
    gap_bounds and chord_bounds, when requested, cover each consecutive pair.
    """

    edge: int
    vertices: tuple[int, ...]
    spans: tuple[tuple[Contact, ...], ...]
    first_forward: bool
    second_forward: bool
    max_gap: float
    vertex_gap: float
    gap_bounds: tuple[float, ...] | None = None
    chord_bounds: tuple[float, ...] | None = None
    max_chord_error: float = 0.0

    @property
    def chord_bound(self):
        """Largest full-segment bound on deviation from the stored edges."""
        return None if self.chord_bounds is None else max(self.chord_bounds)

    @property
    def gap_bound(self):
        """Largest full-chord gap bound on this seam, or None in sampled mode."""
        return None if self.gap_bounds is None else max(self.gap_bounds)


@dataclass(frozen=True)
class TrimSyncReport:
    """Two oriented meshes indexing one vertex array, or a synchronization issue.

    views are the corresponding trimmed surfaces with the refined UV polygons.
    Only the listed seams are shared. Both meshes keep their own orientation,
    per-corner UVs, chart numbers and region indices.
    """

    first: TrimMesh | None
    second: TrimMesh | None
    seams: tuple[TrimSeam, ...]
    views: tuple[TrimmedSurface, ...]
    issues: tuple[TrimSyncIssue, ...]

    @property
    def normal_bound(self):
        """Largest full-triangle angular bound on either face, when available."""
        if self.first is None or self.second is None:
            return None
        a, b = self.first.normal_bound, self.second.normal_bound
        return None if a is None or b is None else max(a, b)

    @property
    def max_gap(self):
        """Largest sampled separation over completed seams, or None on failure."""
        return max((s.max_gap for s in self.seams), default=None)

    @property
    def gap_bound(self):
        """Largest seam upper bound, or None on failure or in sampled mode."""
        if not self.seams or any(s.gap_bounds is None for s in self.seams):
            return None
        return max(s.gap_bound for s in self.seams)

    @property
    def max_chord_error(self):
        """Largest measured deviation from a stored edge, or None on failure."""
        return max((s.max_chord_error for s in self.seams), default=None)

    @property
    def chord_bound(self):
        """Largest seam chord bound, or None on failure or in sampled mode."""
        if not self.seams or any(s.chord_bounds is None for s in self.seams):
            return None
        return max(s.chord_bound for s in self.seams)


def _banks(view):
    result = defaultdict(list)
    for region_id, region in zip(view._keep, view.regions, strict=True):
        for loop in region.loops:
            for span in loop.spans:
                if span.edge is None:
                    continue
                chart = -1 if span.chart is None else span.chart
                for i, (a, b) in zip(span._chords, pairwise(span.uv), strict=True):
                    result[span.edge].append((i, region_id, chart, a, b, span.forward))
    return result


def _ordered(banks, graph, shared):
    ordered = {}
    for i in shared:
        rows = sorted(banks[i])
        size = sum(len(span) - 1 for span in graph.edges[i].spans)
        if (
            len(rows) != size
            or any(j != row[0] for j, row in enumerate(rows))
            or len({row[-1] for row in rows}) != 1
        ):
            raise SyncFailure("ambiguous_bank", i)
        ordered[i] = rows
    return ordered


def _signature(region):
    # Refinement can change the order in which faces are discovered. Match
    # them by directed boundary incidences and chart membership, never area.
    loops = []
    for loop in region.loops:
        spans = [(s.chart, s.edge, s.forward) for s in loop.spans]
        loops.append((loop.kind, loop.simple, frozenset(spans)))
    return (tuple(sorted(p.chart for p in region.pieces)), frozenset(loops))


def _rebuild(view, graph):
    result = surface_regions(view.surface, graph, side=view._report._side)
    if result.issues:
        raise SyncFailure("partition", result.issues[0].edge)
    lookup = {_signature(r): r for r in result.regions}
    keys = [_signature(r) for r in view._report.regions]
    if (
        len(lookup) != len(result.regions)
        or len(set(keys)) != len(keys)
        or set(keys) != lookup.keys()
    ):
        raise SyncFailure("topology")
    aligned = replace(result, regions=tuple(lookup[k] for k in keys))
    return TrimmedSurface(view.surface, aligned, keep=view._keep)


def _boundary(state):
    """Map directed native addresses to the initial indices in this mesh."""
    tri, uv, charts, regions = state
    _, _, slots = _edges(tri)
    result = {}
    for slot in slots:
        row, k = divmod(int(slot), 3)
        j = (k + 1) % 3
        key = (regions[row], charts[row], tuple(uv[row, k]), tuple(uv[row, j]))
        result[key] = int(tri[row, k]), int(tri[row, j])
    return result


@dataclass
class _Bank:
    """One selected side of an edge, aligned to graph order."""

    indices: np.ndarray
    values: np.ndarray
    forward: bool
    charts: np.ndarray
    uv: np.ndarray


def _sites(surface, table, rows, edge, frame):
    """Follow the selected bank, even when it uses the opposite seam chart."""
    forward = rows[0][-1]
    ids = []
    charts = []
    uv = []
    for _, region, chart, a, b, _ in rows:
        pair = table.get((region, chart, a, b))
        if pair is None:
            raise SyncFailure("boundary", edge)
        ids.append(pair if forward else pair[::-1])
        charts.append(chart)
        uv.append((a, b) if forward else (b, a))
    indices = np.array(ids)
    if not np.array_equal(indices[:-1, 1], indices[1:, 0]):
        raise SyncFailure("disconnected", edge)
    uv = np.array(uv)
    values = np.empty((len(ids), 5, 3))
    charts = np.array(charts)
    for chart, group in _groups(charts):
        values[group] = samples(
            surface, None if chart == -1 else int(chart), uv[group, 0], uv[group, 1], frame=frame
        )
    return _Bank(indices, values, forward, charts, uv)


def _bank_bounds(bounds, first, second, gap, error, endpoints, limits):
    """Recheck the actual selected chart pair, including opposite seam banks."""
    charts = np.column_stack((first.charts, second.charts))
    keys, groups = np.unique(charts, axis=0, return_inverse=True)
    result = np.empty((len(gap), 2))
    measured = np.empty_like(result)
    for i, rows in _groups(groups.ravel()):
        result[rows], measured[rows], _ = bounds.enclose(
            keys[i],
            (first.uv[rows], second.uv[rows]),
            gap[rows],
            error[rows],
            endpoints[rows],
            limits,
        )
    return result, measured


def _match(views, states, graph, shared, banks, limits, bounds):
    gap_tol, chord_tol, _ = limits
    frame = common_frame(views[0].surface, views[1].surface)
    tables = [_boundary(state) for state in states]
    seams = []
    partners = ({}, {})
    targets = ({}, {})
    protected = ([], [])
    for edge in shared:
        first, second = (
            _sites(v.surface, t, bank[edge], edge, frame)
            for v, t, bank in zip(views, tables, banks, strict=True)
        )
        left, right = first.indices, second.indices
        a, b = first.values, second.values
        gap, error, start, end = measure(a, b)
        bad = np.flatnonzero((gap.max(axis=1) > gap_tol) | (error.max(axis=1) > chord_tol))
        if len(bad):
            i = int(bad[0])
            raise SyncFailure("boundary_gap", edge, i, float(gap[i].max()), float(error[i].max()))
        # At junctions and chart transitions each incident segment must
        # propose the same partner. Never merge vertices by proximity.
        endpoints = np.empty((len(left), 2, 3))
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            for k, point in enumerate((start[i], end[i])):
                u, v = int(x[k]), int(y[k])
                if partners[0].setdefault(u, v) != v or partners[1].setdefault(v, u) != u:
                    raise SyncFailure("junction", edge, i)
                common = targets[0].setdefault(u, point)
                targets[1][v] = common
                endpoints[i, k] = common
                shift = max(
                    np.linalg.norm(common - a[i, k * 4]), np.linalg.norm(common - b[i, k * 4])
                )
                if shift > chord_tol or shift > gap_tol:
                    raise SyncFailure(
                        "junction_gap",
                        edge,
                        i,
                        float(gap[i, k * 4]),
                        float(shift),
                    )
        # Mesh vertices must be stored in world coordinates. Recheck those
        # actual endpoints against the local traces, including at junctions.
        rounded = (endpoints + frame) - frame
        actual = chord_errors(a, b, rounded[:, 0], rounded[:, 1])
        bad = np.flatnonzero(
            (actual.max(axis=1) > chord_tol) | (actual[:, ::4].max(axis=1) > gap_tol)
        )
        if len(bad):
            i = int(bad[0])
            raise SyncFailure(
                "position_precision",
                edge,
                i,
                float(gap[i].max()),
                float(actual[i].max()),
            )
        upper = None
        measured = np.column_stack((gap.max(axis=1), actual.max(axis=1)))
        if bounds is not None:
            upper, measured = _bank_bounds(bounds, first, second, gap, actual, rounded, limits[:2])
            bad = np.flatnonzero((upper > limits[:2]).any(axis=1))
            if len(bad):
                i = int(bad[0])
                raise SyncFailure(
                    "boundary_gap", edge, i, *map(float, measured[i]), *map(float, upper[i])
                )
        protected[0].extend(left)
        protected[1].extend(right)
        ids = (*map(int, left[:, 0]), int(left[-1, 1]))
        seams.append(
            TrimSeam(
                edge,
                ids,
                graph.edges[edge].spans,
                first.forward,
                second.forward,
                float(measured[:, 0].max()),
                float(gap[:, ::4].max()),
                None if upper is None else tuple(map(float, upper[:, 0])),
                None if upper is None else tuple(map(float, upper[:, 1])),
                float(measured[:, 1].max()),
            )
        )
    world = tuple({i: xyz + frame for i, xyz in side.items()} for side in targets)
    return tuple(seams), partners[1], world, protected


def _combine(first, second, partners):
    # Indices on the first side stay fixed. Append only unpaired vertices.
    free = np.ones(len(second.vertices), dtype=bool)
    free[list(partners)] = False
    remap = np.empty(len(free), dtype=np.intp)
    remap[list(partners)] = list(partners.values())
    remap[free] = len(first.vertices) + np.arange(free.sum())
    vertices = np.concatenate((first.vertices, second.vertices[free]))
    triangles = remap[second.triangles]
    boundary = remap[second.boundary_edges]
    creases = second.crease_edges
    if creases is not None:
        creases = canonical_edges(remap[creases])
    for array in (vertices, triangles, boundary):
        array.setflags(write=False)
    return (
        replace(first, vertices=vertices),
        replace(
            second,
            vertices=vertices,
            triangles=triangles,
            boundary_edges=boundary,
            crease_edges=creases,
        ),
    )


def _mesh_failure(mesh, side):
    """Keep distances and angles separate even when neither mesh can be returned."""
    reason = "mesh_limit"
    error = mesh.max_error if mesh.error_bound is None else mesh.error_bound
    if mesh.reason in ("position_precision", "bound_precision"):
        reason = mesh.reason
        if reason == "position_precision":
            error = mesh.max_vertex_error
    details = {}
    if mesh.normal_errors is not None:
        row = int(mesh.normal_errors.argmax())
        details = {
            "normal_error": float(mesh.normal_errors[row]),
            "normal_chart": int(mesh.charts[row]),
            "normal_region": int(mesh.regions[row]),
            "normal_triangle": tuple(map(tuple, mesh.uv[row].tolist())),
        }
    return SyncFailure(
        reason,
        error=error,
        side=side,
        mesh_reason=mesh.reason,
        normal_bound=mesh.normal_bound,
        **details,
    )


def synchronize_trims(
    first,
    second,
    *,
    gap_tolerance=1e-4,
    chord_tolerance=1e-3,
    max_depth=10,
    max_segments=20000,
    max_triangles=200000,
    bounded=False,
    normals=False,
    conform_creases=False,
    normal_tolerance=None,
    bound_normals=False,
    allow_poles=False,
):
    """Synchronize all graph edges common to two selected trim boundaries.

    Use views partitioned on the first and second sides of the same graph.
    Each must expose a single bank of every common edge. gap_tolerance tests
    the two UV traces at vertices and quarter points. chord_tolerance tests
    both meshes in model units. With bounded=True require numerical upper
    bounds on each paired trace gap, both deviations from the shared chord
    and both sets of UV triangles. max_gap and max_chord_error are sampled.
    Inspect gap_bound and chord_bound for numerical bounds.
    max_segments is shared across common edges and max_triangles applies
    to each mesh. max_depth applies separately to boundary and interior
    refinement. Both meshes sample unpaired diagonals connecting two seam
    vertices, even if the initial chord error passes. Check the resulting
    shell for interference.

    normals=True stores independent analytic corner normals on both
    meshes. An undefined_normal issue withholds the pair.
    conform_creases=True embeds C0 intervals on both sides and requires
    the existing paired chords to survive as exact boundary edges.
    normal_tolerance requests sampled angular refinement of both meshes
    in radians. Screen the paired chords for changes in surface normal
    before fixing their endpoints, then check all triangle samples.
    bound_normals=True also requires full-triangle angular enclosures.
    allow_poles=True accepts verified limiting angles on both sides.
    Seam gaps are measured before rounding the world vertices. An issue
    of position_precision means a rounded seam or mesh vertex failed a check.
    bound_precision means the numerical allowance prevents a bounded pass.
    Check issues before accessing the meshes. A failed check withholds both.
    """
    views = (first, second)
    for view in views:
        if not isinstance(view, TrimmedSurface):
            raise TypeError("expected two TrimmedSurface views")
        view._check()
    graph = first._report._graph
    if graph is None or graph is not second._report._graph:
        raise ValueError("both trims must come from the same intersection graph")
    if (first._report._side, second._report._side) != (
        "first",
        "second",
    ) or first.surface is second.surface:
        raise ValueError("use the first and second sides of two distinct surfaces in graph order")
    check_options(bounded, normals, conform_creases)
    check_poles(allow_poles, bound_normals)
    normal_tolerance = check_angle(normal_tolerance, bound_normals)
    if normal_tolerance is not None:
        conform_creases = normals = True
    gap = _positive(gap_tolerance, "gap_tolerance")
    chord = _positive(chord_tolerance, "chord_tolerance")
    depth = count(max_depth, "max_depth")
    budget = count(max_segments, "max_segments")
    limit = count(max_triangles, "max_triangles")
    limits = gap, chord, depth
    original = [_banks(view) for view in views]
    shared = sorted(original[0].keys() & original[1].keys())
    try:
        if not shared:
            raise SyncFailure("no_shared_edge")
        banks = [_ordered(bank, graph, shared) for bank in original]
        surfaces = first.surface, second.surface
        bounds = SeamBounds(surfaces) if bounded else None
        graph = refine_graph(
            surfaces, graph, shared, limits, budget, bounds, normal_tolerance=normal_tolerance
        )
        if graph is not first._report._graph:
            views = tuple(_rebuild(v, graph) for v in views)
            banks = [_ordered(_banks(view), graph, shared) for view in views]
        states = []
        for view in views:
            try:
                state = _coarse(zip(view._keep, view.regions, strict=True), limit)
                # Match after insertion so that an unpaired break in a
                # protected graph chord cannot pass the boundary check.
                if conform_creases:
                    state = conform(view.surface, state, limit)
                states.append(state)
            except TriangleLimit as exc:
                raise SyncFailure(
                    "mesh_limit", side=view._report._side, mesh_reason="initial_limit"
                ) from exc
        seams, partners, targets, protected = _match(
            views, states, graph, shared, banks, limits, bounds
        )
        meshes = []
        for i, view in enumerate(views):
            mesh = _refine(
                view.surface,
                states[i],
                chord,
                depth,
                limit,
                Constraints(np.array(protected[i]), targets[i]),
                bounded=bounded,
                normals=normals,
                conform_creases=conform_creases,
                normal_tolerance=normal_tolerance,
                bound_normals=bound_normals,
                allow_poles=allow_poles,
            )
            if mesh.truncated:
                raise _mesh_failure(mesh, view._report._side)
            meshes.append(mesh)
        a, b = _combine(*meshes, partners)
        return TrimSyncReport(a, b, seams, views, ())
    except UndefinedNormal:
        return TrimSyncReport(None, None, (), (), (TrimSyncIssue("undefined_normal"),))
    except TriangulationError:
        return TrimSyncReport(None, None, (), (), (TrimSyncIssue("triangulation"),))
    except SyncFailure as exc:
        return TrimSyncReport(None, None, (), (), (exc.issue,))
