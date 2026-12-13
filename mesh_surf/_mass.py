"""Volume moments of a classified triangle boundary."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

import numpy as np

from ._dyadic import cross, dot, lattice
from ._shell import _freeze
from ._solid import SolidReport


@dataclass(frozen=True, eq=False)
class MassProperties:
    """Total mass and model-space center of mass."""

    mass: float
    centroid: np.ndarray


def _density(value):
    if np.ndim(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError("density must be a positive finite scalar")
    rho = float(value)
    if not isfinite(rho) or rho <= 0:
        raise ValueError("density must be a positive finite scalar")
    return Fraction(rho)


def _tetrahedra(vertices, triangles):
    """Accumulate integer numerators per block for the signed tetrahedra (0,a,b,c)."""
    total = np.full(4, Fraction(0), dtype=object)
    for start in range(0, len(triangles), 4096):
        faces = triangles[start : start + 4096]
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        xyz, h = lattice(vertices[ids].tolist())
        volume = 0
        first = [0] * 3
        for i, j, k in indices.reshape(-1, 3).tolist():
            a, b, c = xyz[i], xyz[j], xyz[k]
            det = dot(a, cross(b, c))
            volume += det
            for d in range(3):
                first[d] += det * (a[d] + b[d] + c[d])
        total[0] += Fraction(volume, 6 * h**3)
        total[1:] += [Fraction(x, 24 * h**4) for x in first]
    return total


def _properties(integrals):
    m = integrals[0]
    if float(m) <= 0:
        raise ArithmeticError("nonpositive or unrepresentable mass")
    return MassProperties(float(m), _freeze(np.asarray(integrals[1:] / m, dtype=float)))


def solid_mass_properties(solid, *, density=1.0):
    """Integrate uniform volume density on the stored, material-oriented solid."""
    if not isinstance(solid, SolidReport):
        raise TypeError("expected a SolidReport from classify_solid")
    if not solid.valid or solid._index is None:
        raise ValueError("mass properties require a successfully classified solid")
    rho = _density(density)
    return _properties(_tetrahedra(solid.vertices, solid.triangles) * rho)
