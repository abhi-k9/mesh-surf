"""Even-odd material classification of closed, disjoint shell components."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite

import numpy as np

from ._angles import CornerAngles
from ._containment import nesting
from ._dyadic import cross, dot, lattice
from ._facet_area import FacetArea
from ._shell import ShellReport, _freeze
from ._shell_intersect import _DEFAULT_MAX_PAIRS, ShellIntersectionReport, _search
from ._spatial import count
from ._triangle_tree import TriangleTree


@dataclass(frozen=True)
class SolidBoundary:
    """One boundary in shell component order. Parent and children are component IDs."""

    component: int
    parent: int | None
    children: tuple[int, ...]
    depth: int
    signed_volume: float

    @property
    def cavity(self):
        """Odd-depth boundaries enclose voids in the surrounding material."""
        return self.depth % 2 == 1


@dataclass(frozen=True)
class SolidBody:
    """One material region with its outer component ID and immediate cavity IDs."""

    outer: int
    cavities: tuple[int, ...]
    volume: float


@dataclass(frozen=True, eq=False)
class SolidReport(CornerAngles, FacetArea):
    """Classification and triangles oriented out of the material, or a failure reason.

    The input shell retains its original orientation. On success, flipped marks
    rows reversed relative to shell.triangles. Per-corner UVs follow the same
    permutation. Corner normals also change sign on reversed rows.
    Original face rows still index the source, chart and region.
    """

    shell: ShellReport
    intersections: ShellIntersectionReport | None
    reason: str | None
    boundaries: tuple[SolidBoundary, ...] = ()
    bodies: tuple[SolidBody, ...] = ()
    volume: float | None = None
    triangles: np.ndarray | None = None
    uv: np.ndarray | None = None
    flipped: np.ndarray | None = None
    _index: tuple[TriangleTree, np.ndarray] | None = field(default=None, repr=False)
    corner_normals: np.ndarray | None = None

    @property
    def valid(self):
        return self.reason is None

    @property
    def error_bounds(self):
        return self.shell.error_bounds

    @property
    def error_bound(self):
        return self.shell.error_bound

    @property
    def normal_bounds(self):
        """Orientation reversals preserve each face's angular error."""
        return self.shell.normal_bounds

    @property
    def normal_bound(self):
        return self.shell.normal_bound

    @property
    def crease_edges(self):
        """Undirected shell features retain the same IDs after orientation."""
        return self.shell.crease_edges

    @property
    def vertices(self):
        return self.shell.vertices


def _volume(shell, component):
    """Exact signed tetrahedral sum, in blocks to bound temporary integer storage."""
    total = Fraction(0)
    block = 8192
    for start in range(0, len(component.faces), block):
        faces = shell.triangles[component.faces[start : start + block]]
        ids, entries = np.unique(faces.ravel(), return_inverse=True)
        points, scale = lattice(shell.vertices[ids].tolist())
        numerator = sum(
            dot(points[i], cross(points[j], points[k]))
            for i, j, k in entries.reshape(-1, 3).tolist()
        )
        total += Fraction(numerator, 6 * scale**3)
    return total


def _positive(value):
    """Convert only final quantities to binary64, refusing overflow or underflow."""
    rounded = float(value)
    if not isfinite(rounded) or rounded <= 0:
        raise ArithmeticError("nonpositive or unrepresentable volume")
    return rounded


def _material(shell, parents, depths):
    children = [[] for _ in parents]
    for i, parent in enumerate(parents):
        if parent is not None:
            children[parent].append(i)
    volumes = [_volume(shell, component) for component in shell.components]
    boundaries, bodies = [], []
    total = Fraction(0)
    flips = np.zeros(len(shell.triangles), dtype=bool)
    for i, component in enumerate(shell.components):
        inner = tuple(children[i])
        signed = _positive(volumes[i])
        if depths[i] % 2:
            signed = -signed
            flips[component.faces] = True
        else:
            # Keep the subtraction exact for a very thin wall. Islands inside
            # a cavity are independent bodies and contribute in their own turn.
            material = volumes[i] - sum(volumes[j] for j in inner)
            bodies.append(SolidBody(i, inner, _positive(material)))
            total += material
        boundaries.append(SolidBoundary(i, parents[i], inner, depths[i], signed))
    return tuple(boundaries), tuple(bodies), _positive(total), _freeze(flips)


def _orient(array, flips, *, normals=False):
    if array is None or not flips.any():
        return array
    result = array.copy()
    result[flips] = array[flips, ::-1]
    if normals:
        result[flips] *= -1
    return _freeze(result)


def classify_solid(shell, *, max_pairs=_DEFAULT_MAX_PAIRS):
    """Classify a checked shell as a single even-odd material arrangement.

    Every even-depth boundary starts a body. Its immediate children bound
    cavities, with triangle normals pointing from material into the void.
    Net volume is for the stored triangles. Use separate calls for independently
    modeled solids whose nested boundaries should not subtract material.

    Open or invalid topology, contact, and incomplete interference checks
    withhold all bodies, oriented triangles and volumes. max_pairs has the
    same meaning as in shell_intersections.
    """
    if not isinstance(shell, ShellReport):
        raise TypeError("expected a ShellReport from check_shell or assemble_shell")
    limit = count(max_pairs, "max_pairs")
    if not shell.watertight:
        return SolidReport(shell, None, "not_watertight")
    check, tree, labels = _search(shell, shell, limit)
    if not check.clear:
        reason = "pair_limit" if check.truncated else "interference"
        return SolidReport(shell, check, reason)
    hierarchy = nesting(shell, tree, labels)
    if hierarchy is None:
        return SolidReport(shell, check, "inconsistent_containment")
    try:
        boundaries, bodies, volume, flips = _material(shell, *hierarchy)
    except ArithmeticError:
        return SolidReport(shell, check, "indeterminate_volume")
    return SolidReport(
        shell,
        check,
        None,
        boundaries,
        bodies,
        volume,
        _orient(shell.triangles, flips),
        _orient(shell.uv, flips),
        flips,
        _index=(tree, _freeze(labels)),
        corner_normals=_orient(shell.corner_normals, flips, normals=True),
    )
