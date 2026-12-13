"""Assembly and validation of triangulated shells with explicit vertex identities."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import fsum, isfinite

import numpy as np

from ._angles import CornerAngles, normal_angles
from ._creases import canonical_edges
from ._facet_area import FacetArea
from ._patch import normal_field
from ._shell_join import join_chains
from ._shell_topology import ShellIssue, boundaries, loops, topology
from ._sync import TrimSyncReport
from ._tessellate import TrimMesh, _groups
from ._triangle_split import _key

_ROUNDOFF = 64 * np.finfo(float).eps
_MANIFOLD_ERRORS = {"duplicate_face", "disconnected_fan", "nonmanifold_edge"}


@dataclass(frozen=True, eq=False)
class ShellComponent:
    """One edge-connected component. faces indexes rows of the shell triangles."""

    faces: np.ndarray
    vertex_count: int
    edge_count: int
    boundary_edges: np.ndarray
    boundary_loops: tuple[tuple[int, ...], ...]
    issues: tuple[ShellIssue, ...]
    volume: float | None

    @property
    def manifold(self):
        """Every edge has one or two uses and every vertex has a single fan."""
        return not any(issue.reason in _MANIFOLD_ERRORS for issue in self.issues)

    @property
    def orientable(self):
        """Whether consistent winding is possible, or None on invalid topology."""
        if not self.manifold:
            return None
        return not any(issue.reason == "orientation_conflict" for issue in self.issues)

    @property
    def euler_characteristic(self):
        return self.vertex_count - self.edge_count + len(self.faces)

    @property
    def genus(self):
        """Number of handles of a connected orientable manifold."""
        if not self.orientable:
            return None
        return (2 - len(self.boundary_loops) - self.euler_characteristic) // 2

    @property
    def watertight(self):
        """Closed and consistently oriented with no detected shell defects."""
        return not self.issues and not len(self.boundary_edges)


@dataclass(frozen=True, eq=False)
class ShellReport(CornerAngles, FacetArea):
    """Indexed result in input row order. Reversals also reorder UV corners.

    The optional source, chart, region and UV arrays accompany trim meshes.
    Use shell_intersections to check for geometric contact separately.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    flipped: np.ndarray
    boundary_edges: np.ndarray
    components: tuple[ShellComponent, ...]
    issues: tuple[ShellIssue, ...]
    sources: np.ndarray | None = None
    charts: np.ndarray | None = None
    regions: np.ndarray | None = None
    uv: np.ndarray | None = None
    vertex_maps: tuple[np.ndarray, ...] = ()
    max_join_gap: float = 0.0
    corner_normals: np.ndarray | None = None
    crease_edges: np.ndarray | None = None
    normal_bounds: np.ndarray | None = None
    error_bounds: np.ndarray | None = None

    @property
    def error_bound(self):
        """Largest positional bound after joins in model units."""
        return None if self.error_bounds is None else float(self.error_bounds.max())

    @property
    def normal_bound(self):
        """Largest angular enclosure after any explicit joins, in radians."""
        return None if self.normal_bounds is None else float(self.normal_bounds.max())

    @property
    def boundary_loops(self):
        """Ordered, closed vertex walks for all orientable manifold components."""
        return tuple(loop for component in self.components for loop in component.boundary_loops)

    @property
    def watertight(self):
        """True if every component passes local manifold, closure and geometry checks."""
        return all(component.watertight for component in self.components)


def _freeze(array):
    array.setflags(write=False)
    return array


def _vertices(values):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError("vertices must be a finite (V,3) array")
    return array


def _triangles(values, size):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array) or array.dtype.kind not in "iu":
        raise ValueError("expected a nonempty (T,3) integer array of triangles")
    if array.min() < 0 or array.max() >= size:
        raise ValueError("triangle vertex index out of range")
    if np.any(array == array[:, [1, 2, 0]]):
        raise ValueError("each triangle must reference three distinct indices")
    return array.astype(np.intp, copy=False)


def _degenerate(vertices, triangles):
    """Test area relative to the local edge scale, independent of model units."""
    # Canonical corner order keeps the near-zero decision invariant to winding.
    points = vertices[np.sort(triangles, axis=1)]
    a, b, c = points.transpose(1, 0, 2)
    with np.errstate(over="ignore"):
        scale = np.ptp(points, axis=1).max(axis=1)
    if not np.isfinite(scale).all():
        raise ValueError("triangle span exceeds floating-point range")
    scale[scale == 0] = 1
    cross = np.cross((b - a) / scale[:, None], (c - a) / scale[:, None])
    for i in np.flatnonzero(abs(cross).max(axis=1) <= _ROUNDOFF):
        yield ShellIssue("degenerate_face", tuple(map(int, triangles[i])), (int(i),))


def _signed_volume(vertices, triangles, flip):
    """Accumulate translated tetrahedra, rejecting numerically ambiguous signs."""
    points = vertices[triangles]
    with np.errstate(over="ignore"):
        points -= points[0, 0].copy()
    scale = float(np.max(abs(points)))
    if not isfinite(scale) or scale == 0:
        return None
    a, b, c = (points / scale).transpose(1, 0, 2)
    # Bound cancellation within each determinant as well as between faces.
    p = a * b[:, [1, 2, 0]] * c[:, [2, 0, 1]]
    q = a * b[:, [2, 0, 1]] * c[:, [1, 2, 0]]
    terms = (p - q).sum(axis=1)
    terms[flip] *= -1
    total = fsum(terms)
    if abs(total) <= _ROUNDOFF * (abs(p).sum() + abs(q).sum()):
        return None
    volume = total / 6 * scale * scale * scale
    return volume if isfinite(volume) and volume else None


def _analyze(vertices, triangles):
    labels, flip, counts, free, issues = topology(triangles)
    issues.extend(_degenerate(vertices, triangles))
    by_component = defaultdict(list)
    for issue in issues:
        for i in set(labels[list(issue.faces)]):
            by_component[i].append(issue)
    borders = boundaries(triangles, free, labels, flip)
    components = []
    for i, rows in _groups(labels):
        local = triangles[rows]
        defects = by_component[i]
        edges = borders.get(i, np.empty((0, 2), dtype=np.intp))
        blocked = any(
            d.reason in _MANIFOLD_ERRORS or d.reason == "orientation_conflict" for d in defects
        )
        rings = () if blocked else tuple(loops(edges))
        volume = None
        if not len(edges) and not defects:
            signed = _signed_volume(vertices, local, flip[rows])
            if signed is None:
                issue = ShellIssue("indeterminate_volume", (), (int(rows[0]),))
                defects.append(issue)
                issues.append(issue)
            else:
                if signed < 0:
                    flip[rows] = ~flip[rows]
                volume = abs(signed)
        components.append(
            ShellComponent(
                _freeze(rows),
                len(np.unique(local)),
                int(counts[i]),
                _freeze(edges),
                rings,
                tuple(defects),
                volume,
            )
        )
    triangles[flip] = triangles[flip, ::-1]
    boundary = np.concatenate([c.boundary_edges for c in components])
    return ShellReport(
        _freeze(vertices),
        _freeze(triangles),
        _freeze(flip),
        _freeze(boundary),
        tuple(components),
        tuple(issues),
    )


def check_shell(vertices, triangles):
    """Check and consistently orient one indexed triangle table without editing it.

    Adjacency depends only on vertex IDs. Unused positions are ignored. Open
    components keep the orientation of their first triangle. Closed components
    with reliable signed volume are oriented independently toward positive
    volume. This does not infer cavities or test geometric self-intersections.
    """
    vertices = _vertices(vertices)
    triangles = _triangles(triangles, len(vertices))
    return _analyze(vertices.copy(), triangles.copy())


def _parts(inputs):
    for part in inputs:
        if isinstance(part, TrimSyncReport):
            if part.issues or part.first is None or part.second is None:
                raise ValueError("cannot assemble an unresolved trim pair")
            yield part.first
            yield part.second
        elif isinstance(part, TrimMesh):
            yield part
        else:
            raise TypeError("expected a TrimMesh or successful TrimSyncReport")


def _crease_edges(mesh, triangles):
    if mesh.crease_edges is None:
        return None
    pairs = np.asarray(mesh.crease_edges)
    size = len(mesh.vertices)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= size).any()
    ):
        raise ValueError("invalid trim crease edges")
    pairs = pairs.astype(np.intp, copy=False)
    if len(pairs):
        actual = _key(triangles, triangles[:, [1, 2, 0]], size)
        if not np.isin(_key(*pairs.T, size), actual).all():
            raise ValueError("crease edges must belong to the trim triangles")
    return pairs


def _joined_bounds(meshes, maps, vertices, field):
    pieces = []
    for mesh, ids in zip(meshes, maps, strict=True):
        source = getattr(mesh, field)
        if source is None:
            continue
        values = np.array(source, dtype=float, copy=True)
        if values.shape != (len(mesh.triangles),) or not np.all(values >= 0):
            raise ValueError(f"invalid trim {field}")
        moved = np.any(mesh.vertices != vertices[ids], axis=1)
        if moved.any():
            affected = moved[mesh.triangles].any(axis=1)
            tri = mesh.triangles[affected]
            old = mesh.vertices[tri]
            new = vertices[ids[tri]]
            if field == "error_bounds":
                # The displacement of each barycentric interpolant is
                # bounded by the largest displacement of any of its corners.
                shift = np.hypot.reduce(new - old, axis=2).max(axis=1)
                values[affected] = np.nextafter(values[affected] + shift, np.inf)
                pieces.append(values)
                continue
            # Compare in the original winding. Reorienting both normal
            # fields later preserves their spherical distance.
            a, b, c = old.transpose(1, 0, 2)
            direction, regular = normal_field(b - a, c - a)
            turn = normal_angles(new, direction[:, None])[:, 0]
            angle = values[affected] + turn + 512 * np.finfo(float).eps
            values[affected] = np.where(
                regular & np.isfinite(angle), np.minimum(angle, np.pi), np.inf
            )
        pieces.append(values)
    return _freeze(np.concatenate(pieces)) if len(pieces) == len(meshes) else None


def assemble_shell(*parts, joins=(), tolerance=1e-8):
    """Assemble trim meshes and synchronized pairs. Keep shared vertex tables.

    Each pair expands to two sources in graph order. By default only meshes
    using the same vertices array share IDs. Each optional join is a pair
    of (source, vertex_ids) chains in corresponding order. Every vertex
    group must fit the model-space diameter tolerance. No proximity search.
    If all sources supply corner normals, reorient them with the faces.
    Complete crease edge tables are remapped through joins and deduplicated.
    """
    if np.ndim(tolerance) or not isfinite(float(tolerance)) or float(tolerance) < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    meshes = list(_parts(parts))
    if not meshes:
        raise ValueError("provide at least one trim mesh")
    offsets = {}
    tables, faces, sources, features = [], [], [], []
    size = 0
    for i, mesh in enumerate(meshes):
        if mesh.truncated:
            raise ValueError("cannot assemble a truncated trim mesh")
        key = id(mesh.vertices)
        if key not in offsets:
            offsets[key] = size
            tables.append(_vertices(mesh.vertices))
            size += len(mesh.vertices)
        tri = _triangles(mesh.triangles, len(mesh.vertices))
        n = len(tri)
        if (
            mesh.uv.shape != (n, 3, 2)
            or not np.isfinite(mesh.uv).all()
            or mesh.charts.shape != (n,)
            or mesh.regions.shape != (n,)
        ):
            raise ValueError("invalid trim metadata")
        normals = mesh.corner_normals
        if normals is not None and (normals.shape != (n, 3, 3) or not np.isfinite(normals).all()):
            raise ValueError("invalid trim corner normals")
        features.append(_crease_edges(mesh, tri))
        faces.append(tri + offsets[key])
        sources.append(np.full(n, i, dtype=np.intp))
    maps = [np.arange(len(m.vertices), dtype=np.intp) + offsets[id(m.vertices)] for m in meshes]
    vertices, triangles, maps, gap = join_chains(
        meshes, np.concatenate(tables), np.concatenate(faces), maps, joins, float(tolerance)
    )
    report = _analyze(vertices, triangles)
    uv = np.concatenate([mesh.uv for mesh in meshes])
    uv[report.flipped] = uv[report.flipped, ::-1]
    creases = None
    if all(pairs is not None for pairs in features):
        remapped = [ids[pairs] for ids, pairs in zip(maps, features, strict=True)]
        creases = canonical_edges(np.concatenate(remapped))
    normals = None
    if all(m.corner_normals is not None for m in meshes):
        normals = np.concatenate([m.corner_normals for m in meshes])
        normals[report.flipped] = -normals[report.flipped, ::-1]
        _freeze(normals)
    return replace(
        report,
        sources=_freeze(np.concatenate(sources)),
        charts=_freeze(np.concatenate([m.charts for m in meshes])),
        regions=_freeze(np.concatenate([m.regions for m in meshes])),
        uv=_freeze(uv),
        vertex_maps=tuple(map(_freeze, maps)),
        max_join_gap=gap,
        corner_normals=normals,
        crease_edges=creases,
        error_bounds=_joined_bounds(meshes, maps, vertices, "error_bounds"),
        normal_bounds=_joined_bounds(meshes, maps, vertices, "normal_bounds"),
    )
