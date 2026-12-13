"""Mass and inertia of classified volumes and triangular sheets."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite

import numpy as np

from ._dyadic import cross, dot, lattice
from ._shell import ShellReport, _freeze
from ._solid import SolidReport
from ._spatial import count
from ._tessellate import TrimMesh


@dataclass(frozen=True, eq=False)
class PrincipalInertia:
    """Ascending moments, right-handed axis columns and isolated eigenvalue flags."""

    moments: np.ndarray
    axes: np.ndarray
    isolated: np.ndarray


@dataclass(frozen=True, eq=False)
class MassProperties:
    """Total mass and model-space center of mass."""

    mass: float
    centroid: np.ndarray
    inertia: np.ndarray
    _integrals: np.ndarray = field(repr=False)

    def placed(self, rotation=None, translation=(0, 0, 0)):
        """Transform a part by x' = R x + t, preserving its mass."""
        r = np.eye(3) if rotation is None else rotation
        if np.iscomplexobj(r):
            raise ValueError("rotation must be real")
        r = np.asarray(r, dtype=float)
        with np.errstate(all="ignore"):
            if (
                r.shape != (3, 3)
                or not np.isfinite(r).all()
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-12, rtol=0)
            ):
                raise ValueError("rotation must be an orthogonal 3x3 matrix")
        t = _vector(translation, "translation")
        r = np.array([[Fraction(float(x)) for x in row] for row in r], dtype=object)
        raw = self._integrals.copy()
        m = raw[0]
        first = r @ raw[1:4]
        q = np.empty((3, 3), dtype=object)
        for (i, j), entry in zip(_PAIRS, raw[4:], strict=True):
            q[i, j] = q[j, i] = entry
        q = r @ q @ r.T + np.outer(t, first) + np.outer(first, t) + m * np.outer(t, t)
        raw[1:4] = first + m * t
        raw[4:] = [q[i, j] for i, j in _PAIRS]
        return _properties(raw)

    def principal(self, *, relative_gap=1e-10):
        """Diagonalize the centroidal tensor, flagging ambiguous axes."""
        if np.ndim(relative_gap) or not 0 <= float(relative_gap) < 1:
            raise ValueError("relative_gap must be in [0,1)")
        scale = np.max(np.abs(self.inertia))
        values, axes = np.linalg.eigh(self.inertia / scale)
        if values[0] <= 0 or not np.isfinite(values).all():
            raise ArithmeticError("principal moments unresolved at this precision")
        gaps = np.diff(values) > values[-1] * max(float(relative_gap), 64 * np.finfo(float).eps)
        isolated = np.array([gaps[0], gaps.all(), gaps[1]])
        # Fix the first two signs by the largest component. Choose
        # the last sign to preserve a right-handed frame.
        for column in axes.T[:2]:
            if column[np.argmax(abs(column))] < 0:
                column *= -1
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        with np.errstate(all="ignore"):
            moments = values * scale
        if not np.isfinite(moments).all() or moments[0] <= 0:
            raise ArithmeticError("unrepresentable principal moments")
        return PrincipalInertia(_freeze(moments), _freeze(axes), _freeze(isolated))

    def inertia_about(self, point):
        """Tensor about a model-space reference point in the original axes."""
        return _tensor(_inertia(self._integrals, _vector(point, "point")))

    def axis_moment(self, direction, *, point=None):
        """Moment about a line through point, defaulting to the true centroid."""
        axis = _vector(direction, "direction")
        length2 = axis @ axis
        if not length2:
            raise ValueError("direction must be nonzero")
        origin = None if point is None else _vector(point, "point")
        moment = float((axis @ _inertia(self._integrals, origin) @ axis) / length2)
        if moment <= 0:
            raise ArithmeticError("nonpositive or unrepresentable axis moment")
        return moment


def _vector(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite XYZ vector")
    return np.array([Fraction(float(x)) for x in v], dtype=object)


def _density(value):
    if np.ndim(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError("density must be a positive finite scalar")
    rho = float(value)
    if not isfinite(rho) or rho <= 0:
        raise ValueError("density must be a positive finite scalar")
    return Fraction(rho)


_PAIRS = tuple((i, j) for i in range(3) for j in range(i, 3))


def _moments(vertices, triangles, weights=None):
    """Sum moments of triangles or signed tetrahedra (0,a,b,c) in blocks."""
    total = np.full(10, Fraction(0), dtype=object)
    for start in range(0, len(triangles), 4096):
        faces = triangles[start : start + 4096]
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        xyz, h = lattice(vertices[ids].tolist())
        if weights is None:
            size, den = 4, 6 * h**3
        else:
            ratios = [x.as_integer_ratio() for x in weights[start : start + len(faces)]]
            size, den = 3, max(d for _, d in ratios)
            masses = [n * (den // d) for n, d in ratios]
        mass = 0
        first = [0] * 3
        second = [0] * 6
        for row, (i, j, k) in enumerate(indices.reshape(-1, 3).tolist()):
            a, b, c = xyz[i], xyz[j], xyz[k]
            weight = dot(a, cross(b, c)) if weights is None else masses[row]
            mass += weight
            sums = [a[d] + b[d] + c[d] for d in range(3)]
            for d in range(3):
                first[d] += weight * sums[d]
            # For size barycentric coordinates, diagonal products average
            # 2/(size*(size+1)), off-diagonal products half as much.
            for entry, (u, v) in enumerate(_PAIRS):
                second[entry] += weight * (
                    sums[u] * sums[v] + a[u] * a[v] + b[u] * b[v] + c[u] * c[v]
                )
        total[0] += Fraction(mass, den)
        total[1:4] += [Fraction(x, den * size * h) for x in first]
        total[4:] += [Fraction(x, den * size * (size + 1) * h**2) for x in second]
    return total


def _inertia(integrals, origin=None):
    m = integrals[0]
    center = integrals[1:4] / m
    q = np.empty((3, 3), dtype=object)
    for (i, j), raw in zip(_PAIRS, integrals[4:], strict=True):
        q[i, j] = q[j, i] = raw - m * center[i] * center[j]
    if origin is not None:
        offset = center - origin
        q += m * np.outer(offset, offset)
    return np.eye(3, dtype=int) * q.trace() - q


def _tensor(inertia):
    tensor = np.asarray(inertia, dtype=float)
    if (tensor.diagonal() <= 0).any():
        raise ArithmeticError("nonpositive or unrepresentable inertia")
    return _freeze(tensor)


def _properties(integrals):
    m = integrals[0]
    if float(m) <= 0:
        raise ArithmeticError("nonpositive or unrepresentable mass")
    center = integrals[1:4] / m
    return MassProperties(
        float(m),
        _freeze(np.asarray(center, dtype=float)),
        _tensor(_inertia(integrals)),
        _freeze(integrals),
    )


def _body_moments(solid, body):
    # An island inside a cavity is a separate material body. Preserve
    # the material winding from the classification on each selected bank.
    total = np.full(10, Fraction(0), dtype=object)
    for component in (body.outer, *body.cavities):
        rows = solid.shell.components[component].faces
        total += _moments(solid.vertices, solid.triangles[rows])
    return total


def solid_mass_properties(solid, *, density=1.0, body=None):
    """Use one volume density or a vector aligned with solid.bodies."""
    if not isinstance(solid, SolidReport):
        raise TypeError("expected a SolidReport from classify_solid")
    if not solid.valid or solid._index is None:
        raise ValueError("mass properties require a successfully classified solid")
    if np.ndim(density) == 0:
        rho = _density(density)
        if body is None:
            return _properties(_moments(solid.vertices, solid.triangles) * rho)
        densities = [rho] * len(solid.bodies)
    else:
        if np.shape(density) != (len(solid.bodies),):
            raise ValueError("density must have one entry per body")
        densities = [_density(value) for value in density]
    if body is not None:
        i = count(body, "body")
        if isinstance(body, (bool, np.bool_)) or i >= len(solid.bodies):
            raise ValueError("body must index solid.bodies")
        return _properties(_body_moments(solid, solid.bodies[i]) * densities[i])
    combined = np.full(10, Fraction(0), dtype=object)
    for region, rho in zip(solid.bodies, densities, strict=True):
        combined += _body_moments(solid, region) * rho
    return _properties(combined)


def combine_mass_properties(*parts):
    """Sum physical contributions in a common frame, including any overlaps."""
    if not parts:
        raise ValueError("at least one part is required")
    total = np.full(10, Fraction(0), dtype=object)
    for part in parts:
        if not isinstance(part, MassProperties):
            raise TypeError("expected MassProperties for every part")
        total += part._integrals
    return _properties(total)


def facet_mass_properties(mesh, *, density=1.0):
    """Integrate uniform or per-triangle areal density over stored facets."""
    if not isinstance(mesh, (TrimMesh, ShellReport, SolidReport)):
        raise TypeError("expected a TrimMesh, ShellReport or SolidReport")
    if isinstance(mesh, SolidReport) and not mesh.valid:
        raise ValueError("expected a successfully classified solid")
    if isinstance(mesh, TrimMesh) and mesh.truncated:
        raise ValueError("cannot measure a truncated trim mesh")
    if isinstance(mesh, ShellReport) and mesh.issues:
        raise ValueError("resolve shell issues before measuring")
    areas = mesh.facet_areas
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ArithmeticError("nonpositive or unrepresentable facet area")
    if np.ndim(density) == 0:
        return _properties(
            _moments(mesh.vertices, mesh.triangles, areas.tolist()) * _density(density)
        )
    if np.shape(density) != areas.shape:
        raise ValueError("density must have one entry per triangle")
    # Retain tiny material contributions until the final sum.
    weights = [Fraction(float(a)) * _density(d) for a, d in zip(areas, density, strict=True)]
    return _properties(_moments(mesh.vertices, mesh.triangles, weights))
