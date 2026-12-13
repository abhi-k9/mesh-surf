"""Analytic mass properties of cubes, cavities and simplexes."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from mesh_surf import check_shell, classify_solid, solid_mass_properties

if __package__:
    from .test_shell import OUTWARD, TETRA
    from .test_solid import cube
    from .test_solid_query import solid
else:
    from test_shell import OUTWARD, TETRA
    from test_solid import cube
    from test_solid_query import solid


class MassTests(unittest.TestCase):
    def test_oriented_cavity(self):
        s = solid(cube(3), cube(1, (1, 0, 0)))
        p = solid_mass_properties(s, density=2.5)
        self.assertEqual(p.mass, 520)
        assert_array_equal(p.centroid, [-1 / 26, 0, 0])
        self.assertFalse(p.centroid.flags.writeable)

    def test_far_tetrahedron(self):
        offset = np.array([2**45, -(2**46), 0])
        s = solid((TETRA + offset, OUTWARD[:, ::-1]))
        p = solid_mass_properties(s, density=6)
        self.assertEqual(p.mass, 1.0)
        assert_array_equal(p.centroid, offset + 0.25)

    def test_invalid_geometry_and_density(self):
        shell = check_shell(TETRA, OUTWARD[:-1])
        with self.assertRaises(TypeError):
            solid_mass_properties(shell)
        with self.assertRaisesRegex(ValueError, "classified"):
            solid_mass_properties(classify_solid(shell))
        s = solid(cube(1))
        for rho in (0, -1, True, np.inf, np.nan, [2]):
            with self.assertRaisesRegex(ValueError, "density"):
                solid_mass_properties(s, density=rho)
