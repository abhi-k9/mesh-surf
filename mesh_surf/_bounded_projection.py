"""Best-first distance search over all retained regions of trimmed splines."""

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count as serial

import numpy as np

from ._closest_step import length, solve
from ._distance_bounds import lower_bounds, upper_bounds
from ._project_trim import TrimProjection, _check_neighbors, _project, _views
from ._projection_domain import Domain, _clip
from ._regions import _children
from ._shell import _freeze
from ._solid_query import _model_points
from ._spatial import Piece, _pieces, count
from ._trace import _positive


@dataclass(frozen=True, eq=False)
class BoundedProjection(TrimProjection):
    """Projection with a numerical global distance interval per input point.

    resolved means the distance gap met the request. The inherited converged
    field checks local stationarity independently. Neither field certifies
    uniqueness, position accuracy, or the precision of the original cuts.
    """

    lower_bound: np.ndarray
    upper_bound: np.ndarray
    gap: np.ndarray
    splits: np.ndarray
    depth: np.ndarray
    reason: np.ndarray
    resolved: np.ndarray


@dataclass(eq=False)
class _Cell:
    source: int
    domain: Domain
    piece: Piece
    rows: np.ndarray


def _root_bounds(cell, points, witnesses):
    """Avoid assembling the full point-by-triangle table for long trims."""
    domain, rows = cell.domain, cell.rows
    n = len(rows)
    size = max(1, 8192 // n)
    for start in range(0, len(points), size):
        p = points[start : start + size]
        indices = np.tile(rows, len(p))
        bounds = lower_bounds(
            [cell.piece] * len(p),
            p,
            witnesses[start : start + size],
            domain.triangles[indices],
            domain.xyz[indices, :3],
            np.repeat(np.arange(len(p)), n),
        )
        yield from enumerate(bounds, start)


def _split(parents):
    """Split native nets in batches. Clip from the original UVs every time."""
    domain = parents[0].domain
    pieces = [c.piece for c in parents]
    nets = {k: np.stack([s.nets[k] for s in pieces]) for k in pieces[0].nets}
    cells, nets = _children(np.array([p.cell for p in pieces]), nets)
    depths = np.tile([p.depth + 1 for p in pieces], 4)
    children = _pieces([pieces[0].source] * len(cells), cells, nets, depths, derivative_widths=True)
    regions, origin, owners, uv, rows = [], [], [], [], []
    covered = [set() for _ in parents]
    for j, piece in enumerate(children):
        i = j % len(parents)
        parent = parents[i]
        active = []
        for row in parent.rows:
            triangle = domain.triangles[row]
            clipped = list(_clip(triangle, piece.cell))
            if clipped:
                active.append(row)
                owners.extend([len(regions)] * len(clipped))
                uv.extend(clipped)
                rows.extend([row] * len(clipped))
        if active:
            covered[i].update(active)
            origin.append(i)
            regions.append(_Cell(parent.source, domain, piece, np.array(active)))
    complete = np.array([len(c) == len(p.rows) for c, p in zip(covered, parents, strict=True)])
    return regions, np.array(origin), np.array(owners), np.array(uv), np.array(rows), complete


def _can_split(piece):
    a, b, c, d = piece.cell
    return a < a + (b - a) * 0.5 < b and c < c + (d - c) * 0.5 < d


class _Search:
    """Each query has a separate priority queue, witness and work budget."""

    def __init__(self, points, initial, tolerance, iterations):
        self.points = points
        self.tolerance = tolerance
        self.iterations = iterations
        self.best = initial
        n = len(points)
        self.queues = [[] for _ in range(n)]
        self.sequence = serial()
        self.depth = np.zeros(n, dtype=np.intp)
        self.splits = np.zeros(n, dtype=np.intp)
        self.lower = np.zeros(n)
        self.reason = np.full(n, "", dtype="U15")
        self.changed = np.zeros(n, dtype=bool)

    def push(self, i, bound, cell):
        if bound < self.best.distance[i]:
            heappush(self.queues[i], (bound, next(self.sequence), cell))

    def improve(self, cell, ids, uv, xyz, rows):
        """Retain a better feasible sample even if its Newton solve stalls."""
        d = length(xyz - self.points[ids])
        order = np.argsort(d, kind="stable")
        i = order[np.unique(ids[order], return_index=True)[1]]
        i = i[d[i] < self.best.distance[ids[i]]]
        if not len(i):
            return
        q = ids[i]
        trial = uv[i].copy()
        x, error, steps = solve(
            cell.domain, rows[i], self.points[q], trial, self.tolerance, self.iterations
        )
        distance = length(x - self.points[q])
        worse = distance > d[i]
        if worse.any():
            j = i[worse]
            trial[worse], x[worse], distance[worse] = uv[j], xyz[j], d[j]
            _, error[worse], steps[worse] = solve(
                cell.domain, rows[j], self.points[q[worse]], uv[j], self.tolerance, 0
            )
        best = self.best
        best.distance[q], best.closest[q], best.uv[q] = distance, x, trial
        best.residual[q], best.iterations[q] = error, steps
        best.sources[q], best.charts[q] = cell.source, cell.domain.chart
        best.regions[q] = cell.domain.regions[rows[i]]
        self.changed[q] = True

    def expand(self, requests):
        """Batch splits of one native cell, even at different depths."""
        ids = np.array([q for q, _, _ in requests])
        floor = np.array([lower for _, lower, _ in requests])
        parents = [cell for _, _, cell in requests]
        domain = parents[0].domain
        children, origin, owner, uv, rows, complete = _split(parents)
        self.splits[ids] += 1
        self.depth[ids] = np.maximum(self.depth[ids], [p.piece.depth + 1 for p in parents])
        # A lost polygon cannot safely be discarded at parameter precision.
        self.reason[ids[~complete]] = "precision_limit"
        self.lower[ids[~complete]] = floor[~complete]
        if not children:
            return
        xyz = domain.point(uv.reshape(-1, 2)).reshape(-1, 3, 3)
        q = ids[origin]
        bounds = lower_bounds(
            [c.piece for c in children], self.points[q], self.best.closest[q], uv, xyz, owner
        )
        good = complete[origin[owner]]
        self.improve(
            parents[0],
            np.repeat(q[owner[good]], 3),
            uv[good].reshape(-1, 2),
            xyz[good].reshape(-1, 3),
            np.repeat(rows[good], 3),
        )
        for i, value, child in zip(origin, bounds, children, strict=True):
            # Restricting the domain cannot decrease its true minimum.
            self.push(ids[i], max(floor[i], value), child)

    def run(self, roots, goal, budget, depth):
        for cell in roots:
            for i, bound in _root_bounds(cell, self.points, self.best.closest):
                self.push(i, bound, cell)
        while True:
            groups = defaultdict(list)
            padded = upper_bounds(self.points, self.best.distance)
            for i in np.flatnonzero(self.reason == ""):
                queue = self.queues[i]
                upper = self.best.distance[i]
                self.lower[i] = min(upper, queue[0][0]) if queue else upper
                if padded[i] - self.lower[i] <= goal:
                    self.reason[i] = "tolerance"
                    continue
                # An unattainably small request must not prevent the search
                # from correcting a distant local minimum first.
                margin = padded[i] - upper
                if not queue or (margin > goal and padded[i] - self.lower[i] <= 8 * margin):
                    self.reason[i] = "precision_limit"
                    continue
                bound, _, cell = heappop(queue)
                piece = cell.piece
                if self.splits[i] >= budget:
                    self.reason[i] = "split_limit"
                elif piece.depth >= depth:
                    self.reason[i] = "depth_limit"
                elif not _can_split(piece):
                    self.reason[i] = "precision_limit"
                else:
                    groups[id(piece.source)].append((i, bound, cell))
            if not groups:
                return
            for requests in groups.values():
                self.expand(requests)

    def verify(self, views, atlases):
        best = self.best
        for source, atlas in enumerate(atlases):
            view = views[source]
            take = self.changed & (best.sources == source)
            for chart, domain in atlas.items():
                ids = np.flatnonzero(take & (best.charts == chart))
                if not len(ids):
                    continue
                args = (*domain.args, *best.uv[ids].T)
                if not view.contains(*args).all():
                    raise ArithmeticError(
                        "projection leaves the retained trim at parameter precision"
                    )
                best.on_boundary[ids] = view.on_boundary(*args)
            verify = np.flatnonzero(take & (best.residual <= self.tolerance))
            _check_neighbors(
                view,
                atlas,
                best.charts,
                best.uv,
                verify,
                self.points,
                best.residual,
                self.tolerance,
            )
        best.converged[:] = best.residual <= self.tolerance


def project_trimmed_bounded(
    views,
    points,
    *,
    distance_tolerance=1e-6,
    max_splits=256,
    max_depth=24,
    seed=None,
    tolerance=1e-10,
    max_iterations=24,
):
    """Search the trimmed splines for a distance interval, in model units.

    Start with a local projection on the native cells. Each additional split
    quarters one cell for one query. The per-point budgets exclude initial
    coverage and local solves. The numerical enclosures use floating-point
    safety margins, without a directed-rounding certificate.
    """
    views = _views(views)
    points = _model_points(points)
    goal = _positive(distance_tolerance, "distance_tolerance")
    budget = count(max_splits, "max_splits")
    depth = count(max_depth, "max_depth")
    tolerance = _positive(tolerance, "tolerance")
    iterations = count(max_iterations, "max_iterations")
    atlases = []
    initial = _project(views, points, seed, tolerance, iterations, 0, atlases=atlases)
    roots = [
        _Cell(i, domain, piece, rows)
        for i, atlas in enumerate(atlases)
        for domain in atlas.values()
        for piece, rows in domain.blocks
    ]
    shape = points.shape[:-1]
    flat = points.reshape(-1, 3)
    best = TrimProjection(
        **{
            key: v.reshape((len(flat),) + v.shape[len(shape) :]).copy()
            for key, v in vars(initial).items()
        }
    )
    lower = np.empty(len(flat))
    splits = np.empty(len(flat), dtype=np.intp)
    levels = np.empty_like(splits)
    reason = np.empty(len(flat), dtype="U15")
    # Bound simultaneous frontiers independently of the input grid size.
    for start in range(0, len(flat), 32):
        part = slice(start, start + 32)
        state = TrimProjection(**{key: v[part] for key, v in vars(best).items()})
        search = _Search(flat[part], state, tolerance, iterations)
        search.run(roots, goal, budget, depth)
        search.verify(views, atlases)
        lower[part], splits[part], levels[part], reason[part] = (
            search.lower,
            search.splits,
            search.depth,
            search.reason,
        )

    def result(a):
        return _freeze(a.reshape(shape + a.shape[1:]))

    upper = upper_bounds(flat, best.distance)
    return BoundedProjection(
        **{key: result(a) for key, a in vars(best).items()},
        lower_bound=result(lower),
        upper_bound=result(upper),
        gap=result(upper - lower),
        splits=result(splits),
        depth=result(levels),
        reason=result(reason),
        resolved=result(reason == "tolerance"),
    )
