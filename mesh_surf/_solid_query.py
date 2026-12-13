"""Point location, signed distances and source addresses on classified solids."""

from dataclasses import dataclass

import numpy as np

from ._angles import direction_ranges, facet_directions
from ._containment import _crossing
from ._nearest import nearest, source_bounds
from ._shell import _freeze
from ._solid import SolidReport
from ._triangle_tree import _BATCH


@dataclass(frozen=True, eq=False)
class SolidQuery:
    """Read-only point results with the leading shape of the input.

    faces and components index the classified solid. barycentric weights follow
    solid.triangles, including reversed cavity faces. Source, chart, region and
    UV arrays are available only when the shell came from assembled trims.
    """

    location: np.ndarray
    signed_distance: np.ndarray
    closest: np.ndarray
    faces: np.ndarray
    components: np.ndarray
    barycentric: np.ndarray
    sources: np.ndarray | None
    charts: np.ndarray | None
    regions: np.ndarray | None
    uv: np.ndarray | None
    source_distance_bounds: np.ndarray | None = None
    facet_normals: np.ndarray | None = None
    source_normal_bounds: np.ndarray | None = None

    def normal_angle_bounds(self, direction):
        """Angular intervals at the selected facets, or None without source bounds."""
        if self.source_normal_bounds is None:
            return None
        return direction_ranges(self.facet_normals, self.source_normal_bounds, direction)


def _inside(shell, tree, labels, points, owners):
    """Use symbolic rays at a closest edge or vertex, where one normal can mislead."""
    winding = np.zeros(len(points), dtype=np.intp)
    for queries, rows in tree.rays(points):
        same = labels[rows] == owners[queries]
        for q, row in zip(queries[same], rows[same], strict=True):
            sign = _crossing(shell.vertices[shell.triangles[row]], points[q])
            if sign is None:
                raise ArithmeticError("inconsistent boundary projection")
            winding[q] += sign
    if np.any((winding < 0) | (winding > 1)):
        raise ArithmeticError("inconsistent winding at nearest boundary")
    return winding.astype(bool)


def _batch(solid, points, depths):
    tree, labels = solid._index
    size = len(points)
    inside = np.zeros(size, dtype=bool)
    distance = np.empty(size)
    closest = np.empty((size, 3))
    faces = np.empty(size, dtype=np.intp)
    barycentric = np.empty_like(closest)
    ambiguous = []
    hits = nearest(solid.shell, tree, points)
    for i, hit in enumerate(hits):
        faces[i] = hit.face
        distance[i], closest[i], barycentric[i] = hit.result()
        if hit.inside is not None:
            inside[i] = hit.inside
        elif hit.squared:
            ambiguous.append(i)
    components = labels[faces]
    if ambiguous:
        inside[ambiguous] = _inside(
            solid.shell, tree, labels, points[ambiguous], components[ambiguous]
        )

    # The open segment to a closest point meets no other boundary. The
    # query is thus on the inside or outside of that component, with the
    # exact same ancestors. Odd enclosure counts represent material.
    count = depths[components] + inside
    material = (count % 2 == 1) & (distance != 0)
    location = np.full(size, "exterior")
    location[count > 0] = "void"
    location[material] = "material"
    location[distance == 0] = "boundary"
    distance[material] *= -1
    flipped = solid.flipped[faces]
    barycentric[flipped] = barycentric[flipped, ::-1]
    return location, distance, closest, faces, components, barycentric


def _model_points(points):
    if np.iscomplexobj(points):
        raise ValueError("points must be real")
    points = np.asarray(points, dtype=float)
    if points.shape[-1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("points must be a finite (..., 3) array")
    return points


def query_solid(solid, points):
    """Locate finite model-space points of shape (..., 3) on a valid SolidReport.

    A signed distance is negative in material, positive in an enclosed void
    or the exterior, and zero on the boundary. Exact ties use the lowest
    triangle row. UV addresses interpolate the selected triangle's corners.
    signed_distance measures the stored triangles. When source distance
    bounds are available, the final axis contains lower and upper unsigned
    distances to the retained spline images, also in model units.
    """
    if not isinstance(solid, SolidReport):
        raise TypeError("expected a SolidReport from classify_solid")
    if not solid.valid or solid._index is None:
        raise ValueError("query requires a successfully classified solid")
    points = _model_points(points)
    shape = points.shape[:-1]
    points = points.reshape(-1, 3)
    size = len(points)
    location = np.empty(size, dtype="U8")
    distance = np.empty(size)
    closest = np.empty((size, 3))
    faces = np.empty(size, dtype=np.intp)
    components = np.empty_like(faces)
    barycentric = np.empty_like(closest)
    uv = np.empty((size, 2)) if solid.uv is not None else None
    depths = np.array([b.depth for b in solid.boundaries], dtype=np.intp)
    for start in range(0, size, _BATCH):
        part = slice(start, start + _BATCH)
        (
            location[part],
            distance[part],
            closest[part],
            faces[part],
            components[part],
            barycentric[part],
        ) = _batch(solid, points[part], depths)
        if uv is not None:
            uv[part] = np.einsum("ij,ijk->ik", barycentric[part], solid.uv[faces[part]])

    def result(values):
        return _freeze(values.reshape(shape + values.shape[1:]))

    def field(values):
        return None if values is None else result(values[faces])

    shell = solid.shell
    interval = None
    if solid.error_bounds is not None:
        tree, _ = solid._index
        with np.errstate(all="ignore"):
            interval = result(source_bounds(shell, tree, points, distance, faces))
    directions = np.empty_like(closest)
    for start in range(0, size, _BATCH):
        part = slice(start, start + _BATCH)
        directions[part], _ = facet_directions(solid.vertices[solid.triangles[faces[part]]])
    return SolidQuery(
        result(location),
        result(distance),
        result(closest),
        result(faces),
        result(components),
        result(barycentric),
        field(shell.sources),
        field(shell.charts),
        field(shell.regions),
        None if uv is None else result(uv),
        interval,
        result(directions),
        field(solid.normal_bounds),
    )
