"""Embed finite C0 intervals as indexed edges before chord refinement."""

import numpy as np

from ._arrangement import _cross
from ._trace_domain import _grid, _sharp
from ._triangle_split import TriangleLimit, _edges, _fan, _pairs, _split
from ._triangulate import TriangulationError


def intervals(surface, chart):
    lines, degree = _grid(surface, None if chart == -1 else int(chart))
    for (axis, value), spans in sorted(lines.items()):
        for lo, hi, multiplicity in spans:
            if multiplicity == degree[axis]:
                yield axis, value, lo, hi


def _check_budget(total, limit):
    if total > limit:
        raise TriangleLimit("max_triangles is too small for the crease constraints")


def _insert(state, marked, sites, limit):
    triangles, uv, _, _ = state
    _check_budget(len(triangles) + marked.sum(), limit)
    edges, first, _ = _edges(triangles)
    split = marked.ravel()[first]
    if not np.array_equal(marked, split[edges]):
        raise TriangulationError("inconsistent crease across chart boundary")
    ids = (triangles.max() + np.cumsum(split))[edges]
    return _split(state, sites, ids, marked, uv)


def _endpoint(state, chart, point, limit):
    # Insert in every selected bank independently, even at a shared UV.
    _, uv, charts, _ = state
    a = uv.transpose(2, 0, 1)
    b = a[:, :, [1, 2, 0]]
    det = _cross(a, b, point)
    # Both orientations must make the same decision when cancellation
    # obscures a point on a diagonal, e.g. (0.1, 0.9) on x + y = 1.
    # Only bend an internal, non-axis-aligned diagonal. Leave trim edges
    # and existing knot coordinates untouched.
    delta = abs(b - a)
    scale = np.maximum(
        abs(a - np.asarray(point)[:, None, None]), abs(b - np.asarray(point)[:, None, None])
    )
    allowance = 8 * np.finfo(float).eps * (delta[0] * scale[1] + delta[1] * scale[0])
    ambiguous = (abs(det) <= allowance) & (delta > 0).all(axis=0)
    if ambiguous.any():
        _, _, boundary = _edges(state[0])
        ambiguous.flat[boundary] = False
        # Test strictly between endpoints in both coordinates, excluding
        # nearby vertices. Include the reverse evaluation in the decision.
        for i, target in enumerate(point):
            ambiguous &= (np.minimum(a[i], b[i]) < target) & (target < np.maximum(a[i], b[i]))
        reverse = _cross(b, a, point)
        det[ambiguous & (abs(reverse) <= allowance)] = 0
    inside = (charts == chart) & (det >= 0).all(axis=1)
    rows = np.flatnonzero(inside & (det > 0).all(axis=1))
    marked = (det == 0) & (inside & ((det == 0).sum(axis=1) == 1))[:, None]
    if marked.any():
        state = _insert(state, marked, np.broadcast_to(point, uv.shape), limit)
    if len(rows):
        # Uncut rows form the prefix after an edge split.
        if marked.any():
            rows = np.cumsum(~marked.any(axis=1))[rows] - 1
        _check_budget(len(state[0]) + 2 * len(rows), limit)
        state = _fan(state, rows, np.broadcast_to(point, (len(rows), 2)), state[0].max() + 1)
    return state


def _cut(state, chart, axis, value, lo, hi, limit):
    for end in (lo, hi):
        state = _endpoint(state, chart, (value, end) if axis == 0 else (end, value), limit)
    _, uv, charts, _ = state
    # Compute each crossing in increasing axis order on both incident
    # triangles. The split templates connect the two cuts within a triangle.
    x, y = uv[..., axis], uv[..., 1 - axis]
    end_x = x[:, [1, 2, 0]]
    rows, slots = np.nonzero(
        (charts == chart)[:, None] & (np.minimum(x, end_x) < value) & (np.maximum(x, end_x) > value)
    )
    if not len(rows):
        return state
    forward = x[rows, slots] < value
    next_slot = (slots + 1) % 3
    a = np.where(forward, slots, next_slot)
    b = np.where(forward, next_slot, slots)
    t = (value - x[rows, a]) / (x[rows, b] - x[rows, a])
    other = y[rows, a] + t * (y[rows, b] - y[rows, a])
    active = (lo < other) & (other < hi)
    if not active.any():
        return state
    sites = uv.copy()
    sites[rows, slots, axis] = value
    sites[rows, slots, 1 - axis] = other
    marked = np.zeros(x.shape, dtype=bool)
    marked[rows, slots] = active
    return _insert(state, marked, sites, limit)


def _rectangle(state, segments, limit):
    """Tile a complete panel directly when all its constraints span it."""
    triangles, uv, charts, regions = state
    if len(triangles) != 2 or len(np.unique(triangles)) != 4:
        return None
    lo, hi = uv.min(axis=(0, 1)), uv.max(axis=(0, 1))
    if not np.all((uv == lo) | (uv == hi)):
        return None
    # A rectangular trim may cover just a subset of the native domain.
    # Keep the general path for partial intervals and added boundary sites.
    cuts = [{lo[i], hi[i]} for i in range(2)]
    for axis, value, start, end in segments:
        other = 1 - axis
        if lo[axis] < value < hi[axis] and start < hi[other] and end > lo[other]:
            if start > lo[other] or end < hi[other]:
                return None
            cuts[axis].add(value)
    u, v = map(sorted, cuts)
    size = 2 * (len(u) - 1) * (len(v) - 1)
    _check_budget(size, limit)
    nodes = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    a = np.arange(len(nodes)).reshape(len(v), len(u))[:-1, :-1].ravel()
    b = a + len(u)
    cells = np.column_stack((a, a + 1, b + 1, a, b + 1, b)).reshape(-1, 3)
    return cells, nodes[cells], np.full(size, charts[0]), np.full(size, regions[0])


def conform(surface, state, limit):
    for chart in np.unique(state[2]):
        segments = tuple(intervals(surface, chart))
        if chart == -1 and segments:
            grid = _rectangle(state, segments, limit)
            if grid is not None:
                return grid
        for segment in segments:
            state = _cut(state, chart, *segment, limit)
    return state


def _features(surface, chart):
    yield from intervals(surface, chart)
    if chart != -1:
        # Chart edges run counterclockwise from the bottom. A mixed face
        # splits the original cage edge between two child charts.
        for edge in range(4):
            if _sharp(surface, chart, edge):
                yield (edge + 1) % 2, float(edge in (1, 2)), 0.0, 1.0


def canonical_edges(pairs):
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    edges.setflags(write=False)
    return edges


def crease_edges(surface, state, groups):
    """Collect actual mesh edges within a selected knot or sharp cage edge."""
    triangles, uv, _, _ = state
    selected = np.zeros(triangles.shape, dtype=bool)
    for chart, rows in groups:
        features = tuple(_features(surface, chart))
        if not features:
            continue
        for axis in (0, 1):
            x = uv[rows, :, axis]
            r, k = np.nonzero(x == x[:, [1, 2, 0]])
            order = np.argsort(x[r, k])
            r, k = rows[r[order]], k[order]
            positions = uv[r, k, axis]
            for i, value, start, end in features:
                if i != axis:
                    continue
                group = slice(
                    positions.searchsorted(value), positions.searchsorted(value, side="right")
                )
                a, b = r[group], k[group]
                y = uv[a, b, 1 - axis]
                z = uv[a, (b + 1) % 3, 1 - axis]
                selected[a, b] |= (np.minimum(y, z) >= start) & (np.maximum(y, z) <= end)
    return canonical_edges(_pairs(triangles, np.flatnonzero(selected)))
