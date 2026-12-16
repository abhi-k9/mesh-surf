"""Indexed conforming refinement with separate UV addresses at each triangle corner."""

from dataclasses import dataclass

import numpy as np

from ._angles import CornerAngles, normal_angles
from ._arrangement import _cross
from ._cell_bounds import native_cells
from ._creases import conform, crease_edges
from ._diagonals import center_fan, improve
from ._facet_area import FacetArea
from ._mesh_bounds import mesh_layout
from ._normal_bounds import normal_bounds, singular_corners
from ._spatial import count
from ._tessellation_bounds import TessellationBounds, local_points
from ._trace import _positive
from ._triangle_split import TriangleLimit, _edges, _fan, _key, _pairs, _split
from ._triangulate import TriangulationError, triangulate


@dataclass(frozen=True, eq=False)
class TrimMesh(CornerAngles, FacetArea):
    """A tessellation snapshot. Panel triangles use chart -1.

    vertices is (V,3) in model space. triangles is (T,3) of vertex indices,
    uv is (T,3,2) in native parameters, and charts and regions are (T,).
    Oriented boundary_edges index vertices with the kept face on the left.
    max_error is the largest sampled residual against the stored triangles,
    including max_vertex_error at their corners. Both are in model units.
    error_bounds holds one numerical upper bound per triangle if requested.
    corner_normals, if requested and complete, has shape (T,3,3) and
    follows the source chart at each UV corner, even at shared positions.
    crease_edges holds unique undirected vertex pairs when conforming.
    A truncated result has a reason and retains the last complete pass.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    charts: np.ndarray
    regions: np.ndarray
    boundary_edges: np.ndarray
    max_error: float
    truncated: bool
    max_vertex_error: float = 0.0
    reason: str | None = None
    error_bounds: np.ndarray | None = None
    corner_normals: np.ndarray | None = None
    crease_edges: np.ndarray | None = None
    normal_errors: np.ndarray | None = None
    normal_bounds: np.ndarray | None = None

    @property
    def normal_bound(self):
        """Largest numerical angular bound in radians, or None without bound_normals."""
        return None if self.normal_bounds is None else float(self.normal_bounds.max())

    @property
    def max_normal_error(self):
        """Largest sampled normal angle in radians when angular refinement was requested."""
        return None if self.normal_errors is None else float(self.normal_errors.max())

    @property
    def error_bound(self):
        """Largest full-triangle bound, or None for sampled tessellation."""
        return None if self.error_bounds is None else float(self.error_bounds.max())


def _coarse(selected, limit):
    """Identify only endpoints joined by an uncut interval in the partition."""
    triangles, uv, charts, regions = [], [], [], []
    size = 0
    for region_id, region in selected:
        parents = {}
        ids = {}

        def root(a, parents=parents):
            while a in parents:
                a = parents[a]
            return a

        for a, b in region._joins:
            a, b = root(a), root(b)
            if a != b:
                parents[max(a, b)] = min(a, b)
        for j, piece in enumerate(region.pieces):
            local = triangulate(piece)
            if len(triangles) + len(local) > limit:
                raise TriangleLimit("max_triangles is too small for the trim boundary")
            for tri in local:
                indices = [ids.setdefault(root((j, p)), size + len(ids)) for p in tri]
                triangles.append(indices)
                uv.append(tri)
                charts.append(-1 if piece.chart is None else piece.chart)
                regions.append(region_id)
        size += len(ids)
    return tuple(map(np.asarray, (triangles, uv, charts, regions)))


def _groups(charts):
    """Group triangle indices once, avoiding a full table scan per chart."""
    order = np.argsort(charts, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(charts[order])) + 1):
        yield charts[rows[0]], rows


def _sample(surface, charts, uv):
    points = np.empty((*uv.shape[:-1], 3))
    for chart, rows in _groups(charts):
        points[rows] = local_points(surface, chart, uv[rows])
    return points


def _probes(surface, charts):
    """Cache the positions of knot corners and cell centers once per chart."""
    probes = {}
    for chart in np.unique(charts):
        cells = (
            surface.cells
            if chart == -1
            else (cell for k in range(4) for cell, _ in mesh_layout(surface, (chart, k))[1])
        )
        sites = set()
        for a, b, c, d in cells:
            sites.update(((a, c), (b, c), (b, d), (a, d), (a + (b - a) * 0.5, c + (d - c) * 0.5)))
        uv = np.array(sorted(sites))
        probes[chart] = uv, local_points(surface, chart, uv)
    return probes


def _probe_errors(probes, charts, uv, xyz):
    """Catch small edits between the ordinary triangle samples.

    Restrict probes to triangle boxes before doing barycentric tests. A cell
    in a trimmed-away hole must never force refinement of its neighbors.
    """
    result = np.zeros(len(uv))
    low, high = uv.min(axis=1), uv.max(axis=1)
    for chart, rows in _groups(charts):
        sites, points = probes[chart]
        step = max(1, 262144 // len(rows))
        u, v = low[rows].T
        s, t = high[rows].T
        for first in range(0, len(sites), step):
            x, y = sites[first : first + step].T[:, :, None]
            i, j = np.nonzero((u <= x) & (x <= s) & (v <= y) & (y <= t))
            i, j = i + first, rows[j]
            a, b, c = uv[j].transpose(1, 2, 0)
            p = sites[i].T
            det = _cross(a, b, c)
            if np.any(det <= 0):
                raise TriangulationError("trim triangles collapse at parameter precision")
            w = np.stack((_cross(b, c, p), _cross(c, a, p), _cross(a, b, p)), axis=1) / det[:, None]
            inside = (w >= 0).all(axis=1)
            i, j = i[inside], j[inside]
            # Work relative to a corner to avoid amplifying a model translation.
            weights = w[inside]
            weights /= weights.sum(axis=1, keepdims=True)
            corner = xyz[j, 0]
            approx = corner + np.einsum("ij,ijk->ik", weights[:, 1:], xyz[j, 1:] - corner[:, None])
            np.maximum.at(result, j, np.hypot.reduce(points[i] - approx, axis=1))
    return result


def check_options(bounded, normals, conform_creases=False):
    for name, value in (
        ("bounded", bounded),
        ("normals", normals),
        ("conform_creases", conform_creases),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")


def check_angle(value, bound_normals=False):
    if not isinstance(bound_normals, (bool, np.bool_)):
        raise TypeError("bound_normals must be a boolean")
    if bound_normals and value is None:
        raise ValueError("bound_normals requires normal_tolerance")
    if value is None:
        return None
    if np.ndim(value) or isinstance(value, (bool, np.bool_)) or not 0 < float(value) <= np.pi:
        raise ValueError("normal_tolerance must be in (0, pi] radians")
    return float(value)


def _corner_normals(surface, charts, uv, samples=None):
    """Choose each one-sided limit toward the triangle's UV centroid."""
    result = np.empty((len(uv), 3 if samples is None else 7, 3))
    for chart, group in _groups(charts):
        args = () if chart == -1 else (int(chart),)
        for start in range(0, len(group), 2048):
            rows = group[start : start + 2048]
            corners = uv[rows]
            # Compare differences directly. A rounded centroid can coincide
            # with a knot on translated or very narrow parameter intervals.
            negative = corners[:, [1, 2, 0]] - corners < corners - corners[:, [2, 0, 1]]
            if samples is not None:
                # Midpoints of a constrained edge take the limit on the
                # side of its opposite corner. A rounded centroid may land
                # on an extreme coordinate of a very narrow triangle.
                extra = samples[rows]
                sides = (
                    np.concatenate(
                        (corners[:, [2, 0, 1]], corners.min(axis=1, keepdims=True)), axis=1
                    )
                    < extra
                )
                corners = np.concatenate((corners, extra), axis=1)
                negative = np.concatenate((negative, sides), axis=1)
            code = negative[..., 0] * 2 + negative[..., 1]
            for i, side in enumerate(("++", "+-", "-+", "--")):
                r, k = np.nonzero(code == i)
                if len(r):
                    result[rows[r], k] = surface.normal(*args, *corners[r, k].T, side=side)
    result.setflags(write=False)
    return result


def check_poles(allow_poles, bound_normals):
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    if allow_poles and not bound_normals:
        raise ValueError("allow_poles requires bound_normals")


def tessellate(
    surface,
    selected,
    tolerance,
    max_depth,
    max_triangles,
    *,
    bounded=False,
    normals=False,
    conform_creases=False,
    normal_tolerance=None,
    bound_normals=False,
    allow_poles=False,
):
    check_options(bounded, normals, conform_creases)
    check_poles(allow_poles, bound_normals)
    normal_tolerance = check_angle(normal_tolerance, bound_normals)
    if normal_tolerance is not None:
        conform_creases = normals = True
    tolerance = _positive(tolerance, "chord_tolerance")
    depth = count(max_depth, "max_depth")
    limit = count(max_triangles, "max_triangles")
    state = _coarse(selected, limit)
    if conform_creases:
        state = conform(surface, state, limit)
    return _refine(
        surface,
        state,
        tolerance,
        depth,
        limit,
        bounded=bounded,
        normals=normals,
        conform_creases=conform_creases,
        normal_tolerance=normal_tolerance,
        bound_normals=bound_normals,
        allow_poles=allow_poles,
    )


@dataclass(frozen=True)
class Constraints:
    segments: np.ndarray
    targets: dict

    def masks(self, triangles, first, size, separate):
        pairs = _pairs(triangles, first)
        fixed = np.isin(_key(*pairs.T, size), _key(*self.segments.T, size))
        extra = np.isin(pairs, list(self.targets)).all(axis=1) & ~fixed if separate else None
        return fixed, extra


def _vertex_error(local, world, origin):
    """Check every incident address against the one stored vertex it uses."""
    return float(np.hypot.reduce(local - (world - origin), axis=-1).max())


def _initial_vertices(surface, state, constraints):
    triangles, uv, charts, _ = state
    corners = _sample(surface, charts, uv)
    vertices = np.empty((int(triangles.max()) + 1, 3))
    vertices[triangles] = corners + surface._origin
    if constraints is not None and constraints.targets:
        vertices[list(constraints.targets)] = list(constraints.targets.values())
    return vertices, _vertex_error(corners, vertices[triangles], surface._origin)


def _enclose(bounds, charts, uv, xyz, error, kept, targets):
    # _fan and _split both emit unchanged triangles first, in their input
    # order. Their UVs and positions are immutable throughout refinement.
    result = error.max(axis=1)
    result[: len(kept)] = np.maximum(result[: len(kept)], kept)
    for chart, rows in _groups(charts[len(kept) :]):
        rows = rows + len(kept)
        upper = bounds.enclose(
            chart, uv[rows], xyz[rows], error[rows], None if targets is None else targets[rows]
        )
        result[rows] = np.maximum(result[rows], upper)
    result.setflags(write=False)
    return result


def _mark_edges(uv, spans, error, upper, tolerance):
    """Force progress when a long edge passes at its midpoint alone."""
    failed = error[:, :3] > tolerance
    interior = error[:, 3] if upper is None else upper
    # An isolated interior failure can be invisible along all three sides.
    failed[(interior > tolerance) & ~failed.any(axis=1)] = True
    # An obtuse triangle can retain the same long diagonal forever as its
    # shorter sides keep failing. Split opposite the obtuse angle too.
    # Compare in normalized chart coordinates to ignore native axis units.
    rows = np.flatnonzero(failed.any(axis=1) & ~failed.all(axis=1))
    if len(rows):
        corners = uv[rows]
        delta = (corners - corners[:, [1, 2, 0]]) / spans
        # At vertex C the outgoing edges are CA and -BC, opposite AB.
        obtuse = np.einsum("ijk,ijk->ij", delta[:, [2, 0, 1]], delta[:, [1, 2, 0]]) > 0
        failed[rows] |= obtuse
    return failed


def _angle_pass(surface, state, vertices, samples, cells, target, saved, allow_poles=False):
    """Evaluate only new triangles. Both split templates emit unchanged rows first."""
    triangles, uv, charts, _ = state
    new = slice(len(saved[0]) if saved else 0, None)
    directions = _corner_normals(surface, charts[new], uv[new], samples[new])
    xyz = vertices[triangles[new]]
    measured = normal_angles(xyz, directions).max(axis=1)
    values = [measured, directions[:, :3].copy()]
    if cells is not None:
        values.append(
            normal_bounds(
                cells,
                _groups(charts[new]),
                uv[new],
                xyz,
                measured,
                target,
                pole_surface=surface if allow_poles else None,
            )
        )
    if saved:
        values = [np.concatenate((old, part)) for old, part in zip(saved, values, strict=True)]
    for value in values:
        value.setflags(write=False)
    return values


def _refine(
    surface,
    state,
    tolerance,
    depth,
    limit,
    constraints=None,
    *,
    bounded=False,
    normals=False,
    conform_creases=False,
    normal_tolerance=None,
    bound_normals=False,
    allow_poles=False,
):
    """Append new vertices while keeping any paired boundary segments intact."""
    origin = surface._origin
    if normal_tolerance is not None and constraints is not None:
        features = crease_edges(surface, state, _groups(state[2]))
        state = center_fan(state, constraints.targets, features, limit)
    vertices, vertex_error = _initial_vertices(surface, state, constraints)
    separate = constraints is not None
    _, _, charts, _ = state
    probes = _probes(surface, charts)
    u0, u1, v0, v1 = surface.domain if charts[0] == -1 else (0, 1, 0, 1)
    spans = np.array([u1 - u0, v1 - v0])
    bounds = TessellationBounds(surface, charts) if bounded else None
    cells = None
    if bound_normals:
        selected = None if charts[0] == -1 else np.unique(charts)
        cells = (
            bounds.cells if bounded else native_cells(surface, selected, origin, second_order=False)
        )
    angular_upper = tested_angle = None
    upper, kept = None, ()
    angle_rows = saved = ()
    angular, corner_normals = None, None
    reason = None
    for level in range(depth + 1):
        triangles, uv, charts, _ = state
        if normal_tolerance is not None and constraints is not None:
            features = crease_edges(surface, state, _groups(charts))
            if improve(state, spans, constraints.targets, features):
                kept = saved = ()
        edges, first, boundary = _edges(triangles)
        # Interpolate the actual binary64 output in the spline frame. Keeping
        # ideal spline vertices here would hide storage and seam errors.
        xyz = (vertices - origin)[triangles]
        mid = uv * 0.5 + uv[:, [1, 2, 0]] * 0.5
        samples = np.concatenate((mid, uv.mean(axis=1, keepdims=True)), axis=1)
        linear = np.concatenate(
            (xyz * 0.5 + xyz[:, [1, 2, 0]] * 0.5, xyz.mean(axis=1, keepdims=True)), axis=1
        )
        exact = _sample(surface, charts, samples)
        error = np.hypot.reduce(exact - linear, axis=2)
        error[:, 3] = np.maximum(error[:, 3], _probe_errors(probes, charts, uv, xyz))
        worst = max(float(error.max()), vertex_error)
        if not np.isfinite(worst):
            raise TriangulationError("nonfinite tessellation residual")
        # A rim-to-rim diagonal can cut through the opposite face even
        # when only one side uses it. Sample both interiors independently.
        if constraints is not None:
            fixed, extra = constraints.masks(triangles, first, len(vertices), separate)
            # With a triangular rim there is no diagonal to split. Both
            # faces need an interior sample to avoid a duplicate triangle.
            enclosed = np.flatnonzero(fixed[edges].all(axis=1))
            separate = bool(enclosed.size or (separate and extra.any()))
        if bounds is not None:
            # Ordinary edges can split. A triangle on a fixed seam can
            # retain a long edge at every level, so tighten its bound first.
            targets = (
                None
                if constraints is None
                else np.where(fixed[edges].any(axis=1), tolerance, np.inf)
            )
            upper = _enclose(bounds, charts, uv, xyz, error, kept, targets)
        if normal_tolerance is not None:
            angle_rows = _angle_pass(
                surface,
                state,
                vertices,
                samples,
                cells,
                normal_tolerance,
                saved,
                allow_poles=allow_poles,
            )
            angular, corner_normals = angle_rows[:2]
            if bound_normals:
                angular_upper = angle_rows[2]
                if not allow_poles and level == 0 and charts[0] != -1 and surface._singular:
                    singular = np.zeros(len(uv), dtype=bool)
                    for chart, group in _groups(charts):
                        singular[group] = singular_corners(surface, chart, uv[group])
                    if singular.any():
                        # Every descendant mesh must retain these corners.
                        angular_upper = angular_upper.copy()
                        angular_upper[singular] = np.inf
                        angular_upper.setflags(write=False)
                        reason = "singular_parameter"
                        break
            tested_angle = angle_rows[-1] if bound_normals else angular
        if (
            worst <= tolerance
            and (upper is None or upper.max() <= tolerance)
            and (tested_angle is None or tested_angle.max() <= normal_tolerance)
            and not separate
        ):
            break
        # Vertices are never replaced. A finer pass would inherit this error.
        if vertex_error > tolerance:
            reason = "position_precision"
            break
        if bounds is not None and bounds.exhausted(vertex_error, tolerance):
            reason = "bound_precision"
            break
        if level == depth:
            reason = "depth_limit"
            break

        failed = _mark_edges(uv, spans, error, upper, tolerance)
        if angular is not None:
            failed[tested_angle > normal_tolerance] = True
        split = np.zeros(first.size, dtype=bool)
        split[edges[failed]] = True
        if constraints is not None:
            if (fixed[edges] & (error[:, :3] > tolerance)).any():
                reason = "protected_edge"
                break
            split[fixed] = False
            if enclosed.size:
                if len(triangles) + 2 * len(enclosed) > limit:
                    reason = "triangle_limit"
                    break
                if upper is not None:
                    kept = np.delete(upper, enclosed)
                saved = [np.delete(x, enclosed, axis=0) for x in angle_rows]
                state = _fan(state, enclosed, samples[enclosed, 3], len(vertices))
                centers = exact[enclosed, 3]
                new = centers + origin
                vertex_error = max(vertex_error, _vertex_error(centers, new, origin))
                vertices = np.concatenate((vertices, new))
                continue
            if separate:
                split |= extra
        marked = split[edges]
        if len(triangles) + marked.sum() > limit:
            reason = "triangle_limit"
            break
        mid_ids = (len(vertices) - 1 + np.cumsum(split))[edges]
        new = exact[:, :3].reshape(-1, 3)[first[split]] + origin
        # The two sides of a smooth seam can use different charts. Reuse
        # their midpoint evaluations and check both against the chosen XYZ.
        stored = new[mid_ids[marked] - len(vertices)]
        vertex_error = max(vertex_error, _vertex_error(exact[:, :3][marked], stored, origin))
        separate = False
        vertices = np.concatenate((vertices, new))
        if upper is not None:
            kept = upper[~marked.any(axis=1)]
        saved = [x[~marked.any(axis=1)] for x in angle_rows]
        state = _split(state, mid, mid_ids, marked, xyz)

    a, b, c = uv.transpose(1, 2, 0)
    if not np.all(_cross(a, b, c) > 0):
        raise TriangulationError("trim triangles collapse at parameter precision")
    boundary = _pairs(triangles, boundary)
    for array in (vertices, *state, boundary):
        array.setflags(write=False)
    if reason is not None:
        corner_normals = None
    elif normals and angular is None:
        corner_normals = _corner_normals(surface, charts, uv)
    return TrimMesh(
        vertices,
        *state,
        boundary,
        worst,
        reason is not None,
        vertex_error,
        reason,
        upper,
        corner_normals,
        crease_edges(surface, state, _groups(charts)) if conform_creases else None,
        angular,
        angular_upper,
    )
