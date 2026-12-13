"""Volume moments of a classified triangle boundary."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite

import numpy as np

from ._dyadic import cross, dot, lattice
from ._shell import _freeze
from ._solid import SolidReport
from ._spatial import count


@dataclass(frozen=True, eq=False)
class MassProperties:
    """Total mass and model-space center of mass."""

    mass: float
    centroid: np.ndarray
    inertia: np.ndarray
    _integrals: np.ndarray = field(repr=False)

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


def _tetrahedra(vertices, triangles):
    """Accumulate integer numerators per block for the signed tetrahedra (0,a,b,c)."""
    total = np.full(10, Fraction(0), dtype=object)
    for start in range(0, len(triangles), 4096):
        faces = triangles[start : start + 4096]
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        xyz, h = lattice(vertices[ids].tolist())
        volume = 0
        first = [0] * 3
        second = [0] * 6
        for i, j, k in indices.reshape(-1, 3).tolist():
            a, b, c = xyz[i], xyz[j], xyz[k]
            det = dot(a, cross(b, c))
            volume += det
            sums = [a[d] + b[d] + c[d] for d in range(3)]
            for d in range(3):
                first[d] += det * sums[d]
            # Tetrahedral barycentric products average 1/10 on
            # the diagonal and 1/20 on distinct vertex pairs.
            for entry, (u, v) in enumerate(_PAIRS):
                second[entry] += det * (sums[u] * sums[v] + a[u] * a[v] + b[u] * b[v] + c[u] * c[v])
        total[0] += Fraction(volume, 6 * h**3)
        total[1:4] += [Fraction(x, 24 * h**4) for x in first]
        total[4:] += [Fraction(x, 120 * h**5) for x in second]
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
        total += _tetrahedra(solid.vertices, solid.triangles[rows])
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
            return _properties(_tetrahedra(solid.vertices, solid.triangles) * rho)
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
