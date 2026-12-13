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
        for rho in (0, -1, True, np.inf, np.nan, [2, 3]):
            with self.assertRaisesRegex(ValueError, "density"):
                solid_mass_properties(s, density=rho)

    def test_full_centroidal_tensor(self):
        for x in (0, 2**46):
            p = solid_mass_properties(solid((TETRA + x, OUTWARD)), density=6)
            expected = np.full((3, 3), 1 / 80)
            np.fill_diagonal(expected, 3 / 40)
            assert_array_equal(p.inertia, expected)
            self.assertFalse(p.inertia.flags.writeable)

    def test_thin_wall(self):
        from fractions import Fraction

        a, b = 0.85, float(np.nextafter(0.85, 0))
        p = solid_mass_properties(solid(cube(a), cube(b)))
        expected = float(Fraction(16, 3) * (Fraction(a) ** 5 - Fraction(b) ** 5))
        assert_array_equal(p.inertia, expected * np.eye(3))

    def test_body_selection(self):
        s = solid(cube(5), cube(3), cube(0.5, (1, 0, 0)))
        for i, b in enumerate(s.bodies):
            p = solid_mass_properties(s, body=np.int64(i))
            self.assertEqual(p.mass, b.volume)
            assert_array_equal(p.centroid, [int(b.outer == 2), 0, 0])
        for bad in (True, -1, 2, 0.5):
            with self.assertRaisesRegex(ValueError, "body"):
                solid_mass_properties(s, body=bad)

    def test_material_densities(self):
        s = solid(cube(1), cube(1, (4, 0, 0)))
        p = solid_mass_properties(s, density=[1, 3])
        self.assertEqual(p.mass, 32)
        assert_array_equal(p.centroid, [3, 0, 0])
        assert_array_equal(p.inertia, np.diag([64 / 3, 64 / 3 + 96, 64 / 3 + 96]))
        self.assertEqual(solid_mass_properties(s, density=[1, 3], body=1).mass, 24)
        for invalid in ([0, 1], [1], [[1, 2]], [np.inf, 2]):
            with self.assertRaisesRegex(ValueError, "density"):
                solid_mass_properties(s, density=invalid)
