"""Incidence and continuation of regular arcs between surface junctions."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np

from ._coincidence import same_geometry
from ._continuation import Sample
from ._intersect import Contact, IntersectionReport, intersections
from ._junction import Junctions, matching_site
from ._singular import SingularReport, singular_intersections
from ._trace import TraceIssue, _limits, _regular, _remember, _sample, _walk


@dataclass(frozen=True)
class EdgeEnd:
    """An incidence, distinguishing the two ends even for a loop."""

    edge: int
    at_start: bool


@dataclass(frozen=True)
class IntersectionNode:
    """One representative site, all incident ends and the through paths."""

    kind: str
    contact: Contact
    ends: tuple[EdgeEnd, ...]
    continuations: tuple[tuple[EdgeEnd, EdgeEnd], ...]

    @property
    def degree(self):
        return len(self.ends)


@dataclass(frozen=True)
class IntersectionEdge:
    """An arc between node indices, split into spans at chart changes."""

    start: int
    end: int
    spans: tuple[tuple[Contact, ...], ...]


@dataclass(frozen=True)
class IntersectionGraph:
    """A numerical multigraph with both discovery reports and trace issues."""

    nodes: tuple[IntersectionNode, ...]
    edges: tuple[IntersectionEdge, ...]
    issues: tuple[TraceIssue, ...]
    search: IntersectionReport
    singular: SingularReport
    _sources: tuple = field(default=(), repr=False, compare=False)

    def paths(self):
        """Partition edges into maximal smooth traversals, open ones first.

        Each EdgeEnd says which edge to take and where to enter it. Follow
        the spans backwards when at_start is false. An isolated node has
        no traversal. A closed path uses each edge once.
        """
        through = {}
        for node in self.nodes:
            for a, b in node.continuations:
                through[a], through[b] = b, a
        visited, paths = set(), []
        ends = [end for n in self.nodes for end in n.ends]
        for start in sorted(ends, key=lambda end: end in through):
            path = []
            end = start
            while end is not None and end.edge not in visited:
                visited.add(end.edge)
                path.append(end)
                end = through.get(EdgeEnd(end.edge, not end.at_start))
            if path:
                paths.append(tuple(path))
        return tuple(paths)

    def path_spans(self, path):
        """Yield a path's contact spans in travel order, retaining both ends."""
        for entry in path:
            spans = self.edges[entry.edge].spans
            if entry.at_start:
                yield from spans
            else:
                for span in reversed(spans):
                    yield span[::-1]


def _in_region(seed, region):
    """Check a paired UV point against a fan of the convex overlap polygon."""
    first = region.boundary[0]
    if seed.domain.charts != (first.first.chart, first.second.chart):
        return False
    uv = np.array([c.first.uv + c.second.uv for c in region.boundary])
    delta = (seed.x - uv[0]) / seed.domain.span
    offsets = (uv[1:] - uv[0]) / seed.domain.span
    eps = 1e-10
    for left, right in pairwise(offsets):
        basis = np.column_stack((left, right))
        coeff = np.linalg.lstsq(basis, delta, rcond=None)[0]
        if (
            min(coeff) >= -eps
            and sum(coeff) <= 1 + eps
            and np.max(abs(basis @ coeff - delta)) <= eps
        ):
            return True
    return False


class _Builder:
    def __init__(self, surfaces, limits, singular):
        self.surfaces = surfaces
        self.limits = limits
        self.issues = []
        self.traced = defaultdict(list)
        self.edges = []
        self.junctions = Junctions(surfaces, singular, limits, self.issues)
        self.nodes = [(p.kind, a) for p, a in zip(self.junctions.points, self.junctions.centers)]
        self.ends = defaultdict(list)
        self.rays = {}

    def _endpoint(self, kind, sample):
        if kind in ("crease", "vertex"):
            for i, (other, b) in enumerate(self.nodes):
                if other not in (kind, "branch"):
                    continue
                x = matching_site(b, sample, self.limits.tolerance, across_creases=True)
                if x is not None:
                    # Two marches can reach one crease node at slightly different UVs.
                    # Use its existing address in the incoming charts so the
                    # two trim polygons meet exactly. Recheck both sheets.
                    aligned = Sample(sample.domain, x)
                    if aligned.distance <= self.limits.tolerance and not sample.domain.shared(x):
                        return i, aligned
        if kind not in ("boundary", "closed", "crease"):
            self.issues.append(TraceIssue(sample.contact, kind))
        self.nodes.append((kind, sample))
        return len(self.nodes) - 1, sample

    def _add(self, a, b, spans):
        i = len(self.edges)
        self.edges.append(IntersectionEdge(a, b, spans))
        self.ends[a].append(EdgeEnd(i, True))
        self.ends[b].append(EdgeEnd(i, False))

    def branches(self):
        """Walk each unused ray, consuming the incoming ray at the far end."""
        for key, launch in self.junctions.starts.items():
            if key in self.rays:
                continue
            spans, reason = _walk(
                launch.start,
                launch.sign,
                replace(self.limits, steps=self.limits.steps - 1),
                targets=self.junctions,
                step=launch.step,
            )
            spans[0].insert(0, launch.center)
            tip = spans[-1][-1]
            arrival = self.junctions.arrivals.get(tip) if reason == "branch" else None
            if arrival and sum(len(s) - 1 for s in spans) >= self.limits.steps:
                reason, arrival = "step_limit", None
            if arrival and (arrival.key == key or arrival.key in self.rays):
                reason, arrival = "ambiguous", None
            if arrival:
                spans[-1].append(arrival.center)
                end = arrival.node
                self.rays[arrival.key] = EdgeEnd(len(self.edges), False)
            else:
                end, spans[-1][-1] = self._endpoint(
                    "unresolved" if reason in ("branch", "closed") else reason, tip
                )
            self.rays[key] = EdgeEnd(len(self.edges), True)
            _remember(spans, self.traced)
            samples = tuple(tuple(p.contact for p in span) for span in spans if len(span) > 1)
            self._add(launch.node, end, samples)

    def regular(self, seeds, regions):
        def known(seed):
            if not isinstance(seed.frame, str):
                return False
            return any(
                matching_site(b, seed, self.limits.tolerance, polished=seed.frame == p.kind)
                is not None
                for p, b in zip(self.junctions.points, self.junctions.centers)
            ) or any(_in_region(seed, r) for r in regions)

        curves = _regular(self.surfaces, seeds, self.limits, self.issues, self.traced, known)
        for curve in curves:
            spans = list(curve.spans)
            start = _sample(self.surfaces, spans[0][0], self.limits.tolerance)
            a, first = self._endpoint(curve.start_reason, start)
            b = a
            if not curve.closed:
                end = _sample(self.surfaces, spans[-1][-1], self.limits.tolerance)
                b, last = self._endpoint(curve.end_reason, end)
                if first is not start:
                    spans[0] = (first.contact, *spans[0][1:])
                if last is not end:
                    spans[-1] = (*spans[-1][:-1], last.contact)
            self._add(a, b, tuple(spans))

    def result(self, search, singular, sources):
        nodes = []
        for i, (kind, a) in enumerate(self.nodes):
            ends = tuple(self.ends[i])
            pairs = []
            if kind == "closed":
                pairs.append(ends)
            if kind == "branch":
                for k in (0, 2):
                    left, right = self.rays.get((i, k)), self.rays.get((i, k + 1))
                    if left and right:
                        pairs.append((left, right))
            nodes.append(IntersectionNode(kind, a.contact, ends, tuple(pairs)))
        return IntersectionGraph(
            tuple(nodes), tuple(self.edges), tuple(self.issues), search, singular, sources
        )


def intersection_graph(
    first,
    second=None,
    *,
    tolerance=1e-8,
    chord_tolerance=1e-4,
    max_step=None,
    max_steps=2048,
    max_depth=5,
    max_pairs=20000,
    isolate=False,
):
    """Trace regular arcs and reconnect opposite rays of quadratic crossings.

    Omit second for a self query. The graph retains the regular and singular
    searches. The pair budget applies to each independently. Use isolate=True
    for extra regular component discovery. Inspect both reports and issues
    before relying on a graph. Shared areas are in singular.regions.
    """
    limits = _limits(tolerance, chord_tolerance, max_step, max_steps)
    surfaces = first, first if second is None else second
    options = {"tolerance": tolerance, "max_depth": max_depth, "max_pairs": max_pairs}
    # When both maps agree everywhere the diagonal is an area. Only
    # distinct parameter sites can add regular arcs to the graph.
    other = first if same_geometry(*surfaces) else surfaces[1]
    search = intersections(first, other, isolate=isolate, **options)
    singular = singular_intersections(*surfaces, **options)
    builder = _Builder((first, other), limits, singular)
    builder.branches()
    builder.regular(search.contacts, singular.regions)
    return builder.result(search, singular, tuple(s._revision for s in surfaces))
