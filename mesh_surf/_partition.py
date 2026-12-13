"""Partition an oriented spline atlas by the sampled edges of an intersection graph."""

from collections import deque
from dataclasses import dataclass, field
from itertools import groupby
from math import fsum

from ._arrangement import EPS, UV, InvalidCut, area, coords, faces, locate, split, walks
from ._cut_atlas import Atlas, along, sides
from ._graph import IntersectionGraph
from ._mesh import valid_id
from ._trace import _positive


@dataclass(frozen=True)
class RegionPiece:
    """A chart polygon in native UV with its counterclockwise shell and clockwise holes."""

    chart: int | None
    outer: tuple[UV, ...]
    holes: tuple[tuple[UV, ...], ...]

    @property
    def uv_area(self):
        return area(self.outer) + fsum(area(h) for h in self.holes)

    def contains(self, u, v):
        """Include the boundary, so both neighbors own a cut sample."""
        eps = EPS * min(max(axis) - min(axis) for axis in zip(*self.outer))
        return locate(self.outer, (u, v), eps) >= 0 and all(
            locate(r, (u, v), eps) <= 0 for r in self.holes
        )


@dataclass(frozen=True)
class BoundarySpan:
    """An oriented UV polyline. Natural boundary segments can have no graph edge."""

    chart: int | None
    uv: tuple[UV, ...]
    edge: int | None
    side: str | None
    forward: bool | None
    _chords: tuple[int, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class BoundaryLoop:
    """Oriented loop with the region on its left in every chart."""

    kind: str
    spans: tuple[BoundarySpan, ...]
    simple: bool = True

    @property
    def signed_uv_area(self):
        """Signed area only when the entire loop uses one chart."""
        if len({s.chart for s in self.spans}) != 1:
            return None
        return area(tuple(p for s in self.spans for p in s.uv))


@dataclass(frozen=True)
class SurfaceRegion:
    """Connected chart pieces and the actual boundaries after joining seams."""

    pieces: tuple[RegionPiece, ...]
    loops: tuple[BoundaryLoop, ...]
    _joins: tuple = field(default=(), repr=False, compare=False)

    @property
    def outer(self):
        """The outer loop when the original component is a disk."""
        return next((loop for loop in self.loops if loop.kind == "outer"), None)

    @property
    def holes(self):
        """The loops classified as holes on a disk."""
        return tuple(loop for loop in self.loops if loop.kind == "hole")

    @property
    def uv_area(self):
        """Sum of native parameter areas, independent of model-space stretching."""
        return fsum(p.uv_area for p in self.pieces)


@dataclass(frozen=True)
class PartitionIssue:
    reason: str
    chart: int | None = None
    edge: int | None = None


@dataclass(frozen=True)
class SurfaceRegionReport:
    regions: tuple[SurfaceRegion, ...]
    issues: tuple[PartitionIssue, ...]
    _seams: tuple = field(default=(), repr=False)
    _sources: tuple = field(default=(), repr=False, compare=False)
    _graph: IntersectionGraph | None = field(default=None, repr=False, compare=False)
    _side: str | None = field(default=None, repr=False, compare=False)

    def locate(self, u, v, *, chart=None):
        """All owning regions, including the neighbors on a cut or a seam."""
        if self._seams:
            chart = valid_id(chart, len(self._seams), "chart")
        sites = {chart: (u, v)}
        if self._seams:
            todo = [chart]
            for face in todo:
                x, y = sites[face]
                for k in sides((x, y)):
                    link = self._seams[face][k]
                    if link and link[0] not in sites:
                        other, j = link
                        sites[other] = along(j, 1 - (x, y, 1 - x, 1 - y)[k])
                        todo.append(other)
        return tuple(
            i
            for i, r in enumerate(self.regions)
            if any(p.chart in sites and p.contains(*sites[p.chart]) for p in r.pieces)
        )


def _components(neighbors):
    seen = set()
    for root in neighbors:
        if root in seen:
            continue
        todo = [root]
        seen.add(root)
        for x in todo:
            for y in neighbors[x]:
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        yield todo


def _disks(atlas):
    """Only a connected orientable disk has V - E + F = 1."""
    if atlas.panel:
        return {None}
    neighbors = {i: [p[0] for p in row if p] for i, row in enumerate(atlas.seams)}
    disks = set()
    for charts in _components(neighbors):
        vertices = {v for c in charts for v in atlas.faces[c]}
        edges = {e for c in charts for e, _ in atlas.sides[c]}
        if len(vertices) - len(edges) + len(charts) == 1:
            disks.update(charts)
    return disks


def _pieces(atlas):
    """Assign a face to each half-edge, then pair opposing perimeter chords."""

    def native(ring):
        return tuple(atlas.native(p) for p in coords(ring))

    pieces, edges = [], []
    unmatched = {}
    for chart in atlas.faces:
        for outer, holes in faces(chart, atlas.lines(chart)):
            i = len(pieces)
            piece = RegionPiece(chart, native(outer), tuple(map(native, holes)))
            if not piece.uv_area > 0:
                raise InvalidCut("degenerate", chart)
            pieces.append(piece)
            for ring in (outer, *holes):
                for edge in ring:
                    edge.face = i
                    edges.append(edge)
                    if edge.twin is None:
                        a, b = edge.a.key, edge.b.key
                        other = unmatched.pop((b, a), None)
                        if other is None:
                            unmatched[a, b] = edge
                        else:
                            edge.twin, other.twin = other, edge
    return pieces, edges


def _successor(edge):
    """Cross internal seams until the next surviving boundary chord."""
    other = edge.next
    while other.seam:
        other = other.twin.next
    return other


def _depths(boundaries):
    """Distance in the dual graph from a natural boundary of the surface."""
    queue = deque()
    depth = {}
    for i, edges in enumerate(boundaries):
        if any(e.twin is None for e in edges):
            depth[i] = 0
            queue.append(i)
    while queue:
        i = queue.popleft()
        for e in boundaries[i]:
            if e.twin is not None and e.twin.face not in depth:
                depth[e.twin.face] = depth[i] + 1
                queue.append(e.twin.face)
    return depth


def _spans(atlas, ring):
    def key(e):
        return e.chart, e.source

    # Start at a real span break if the walk began mid-edge.
    for i, e in enumerate(ring):
        if key(ring[i - 1]) != key(e):
            ring = ring[i:] + ring[:i]
            break
    for (chart, source), group in groupby(ring, key):
        run = list(group)
        uv = tuple(atlas.native(h.a.uv) for h in run) + (atlas.native(run[-1].b.uv),)
        if source is None:
            yield BoundarySpan(chart, uv, None, None, None)
        else:
            chords = tuple(h.source.chord for h in run)
            yield BoundarySpan(chart, uv, source.edge, source.side, source.forward, chords)


def _rings(edges):
    for path in walks(edges, _successor):
        # Cutting once across an annulus exposes both sides of the same
        # arc on one boundary. Its two copies must stay in travel order.
        members = set(path)
        if any(e.twin in members for e in path):
            for i, e in enumerate(path):
                if path[i - 1] is e.twin:
                    raise InvalidCut("open_cut", e.chart, e.source.edge)
            yield path, False
        else:
            for ring in split(path):
                yield ring, True


def _assemble(atlas):
    pieces, edges = _pieces(atlas)
    # Connectivity across intervals only. A shared vertex is insufficient.
    neighbors = {i: [] for i in range(len(pieces))}
    for e in edges:
        if e.seam:
            neighbors[e.face].append(e.twin.face)
    groups = list(_components(neighbors))
    owner = {p: i for i, group in enumerate(groups) for p in group}
    # Each direction of an uncut seam supplies one endpoint correspondence.
    # Retain piece-local identities so the two banks of a slit stay distinct.
    local = {p: j for group in groups for j, p in enumerate(group)}
    joins = [[] for _ in groups]
    for e in edges:
        if e.seam:
            a = local[e.face], e.a.uv
            b = local[e.twin.face], e.twin.b.uv
            joins[owner[e.face]].append((a, b))
    boundaries = [[] for _ in groups]
    for e in edges:
        e.face = owner[e.face]
        if not e.seam:
            boundaries[e.face].append(e)
    disks = _disks(atlas)
    depth = _depths(boundaries)
    for i, indices in enumerate(groups):
        loops = []
        disk = pieces[indices[0]].chart in disks
        for ring, simple in _rings(boundaries[i]):
            kind = "boundary"
            if disk:
                outside = any(e.twin is None or depth[e.twin.face] < depth[i] for e in ring)
                kind = "outer" if outside else "hole"
            loops.append(BoundaryLoop(kind, tuple(_spans(atlas, ring)), simple))
        if disk and sum(loop.kind == "outer" for loop in loops) != 1:
            raise InvalidCut("containment", pieces[indices[0]].chart)
        loops.sort(key=lambda loop: loop.kind == "hole")
        yield SurfaceRegion(tuple(pieces[j] for j in indices), tuple(loops), tuple(joins[i]))


def surface_regions(surface, graph, *, side="first", tolerance=1e-8):
    """Partition a panel or mesh using one side of a sampled intersection graph.

    Select first or second according to the original query, or both for self
    intersections. Tolerance checks the stored samples in model units. The
    returned UV polygons follow straight chords. Check issues before using
    any region. Unresolved searches can leave a tentative partition.
    """
    if not isinstance(graph, IntersectionGraph):
        raise TypeError("expected an IntersectionGraph")
    if side not in ("first", "second", "both"):
        raise ValueError("side must be 'first', 'second' or 'both'")
    tolerance = _positive(tolerance, "tolerance")
    atlas = Atlas(surface)
    if any(r.stale for r in graph._sources):
        raise ValueError("graph sites no longer match the inputs after an edit")
    if graph._sources:
        first, second = graph._sources
        if (side != "second" and surface._revision is not first) or (
            side != "first" and surface._revision is not second
        ):
            raise ValueError("surface must be the original input on the selected graph side")
    issues = []
    for name, report in (("search", graph.search), ("singular", graph.singular)):
        if report.truncated:
            issues.append(PartitionIssue(name + "_truncated"))
        if report.unresolved:
            issues.append(PartitionIssue(name + "_unresolved"))
    if graph.issues:
        issues.append(PartitionIssue("trace"))
    if graph.singular.regions:
        issues.append(PartitionIssue("coincident"))
    if graph.singular.regions or graph.search.truncated or graph.singular.truncated or graph.issues:
        return SurfaceRegionReport((), tuple(issues))
    try:
        for i, e in enumerate(graph.edges):
            for name in ("first", "second") if side == "both" else (side,):
                atlas.add(i, e.spans, name, tolerance)
        result = tuple(_assemble(atlas))
    except InvalidCut as exc:
        issues.append(PartitionIssue(exc.reason, exc.chart, exc.edge))
        result = ()
    sources = (surface._revision, *graph._sources)
    return SurfaceRegionReport(result, tuple(issues), atlas.seams, sources, graph, side)
