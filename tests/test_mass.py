"""Analytic mass properties of cubes, cavities and simplexes."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from mesh_surf import (
    check_shell,
    classify_solid,
    combine_mass_properties,
    facet_mass_properties,
    solid_mass_properties,
)

if __package__:
    from .test_shell import OUTWARD, TETRA
    from .test_solid import cube
    from .test_solid_query import solid
    from .test_trim import plane, whole
else:
    from test_shell import OUTWARD, TETRA
    from test_solid import cube
    from test_solid_query import solid
    from test_trim import plane, whole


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

    def test_reference_point_and_line(self):
        p = solid_mass_properties(solid(cube(1)))
        q = p.inertia_about([3, 4, 0])
        assert_array_equal(
            q,
            np.diag([16 / 3 + 128, 16 / 3 + 72, 16 / 3 + 200])
            + np.array([[0, -96, 0], [-96, 0, 0], [0, 0, 0]]),
        )
        for s in (1e-300, -1, 1e300):
            self.assertEqual(p.axis_moment([0, 0, s], point=[3, 4, 0]), 616 / 3)
        self.assertEqual(p.axis_moment([1, 0, 0], point=[1e250, 0, 0]), 16 / 3)
        for bad in ([0, 0, 0], [np.inf, 0, 0], [1]):
            with self.assertRaisesRegex(ValueError, "direction"):
                p.axis_moment(bad)
        with self.assertRaisesRegex(ValueError, "point"):
            p.inertia_about([1, 2])

    def test_principal_axes(self):
        xyz, tri = cube(1)
        rot = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]])
        p = solid_mass_properties(solid(((xyz * [1, 2, 3]) @ rot, tri)))
        frame = p.principal()
        self.assertTrue(frame.isolated.all())
        np.testing.assert_allclose(frame.moments, [80, 160, 208])
        self.assertAlmostEqual(np.linalg.det(frame.axes), 1)
        np.testing.assert_allclose(
            (frame.axes * frame.moments) @ frame.axes.T, p.inertia, atol=1e-12
        )
        self.assertFalse(frame.axes.flags.writeable)
        self.assertFalse(solid_mass_properties(solid(cube(1))).principal().isolated.any())
        self.assertFalse(p.principal(relative_gap=0.5).isolated.any())
        with self.assertRaisesRegex(ValueError, "relative_gap"):
            p.principal(relative_gap=-1)

    def test_assembly(self):
        regions = (cube(1), cube(2, (5, 0, 0)), cube(1, (-5, 0, 0)))
        parts = [
            solid_mass_properties(solid(region), density=i + 1) for i, region in enumerate(regions)
        ]
        direct = solid_mass_properties(solid(*regions), density=[1, 2, 3])
        nested = combine_mass_properties(parts[2], combine_mass_properties(*parts[:2]))
        for p in (nested, combine_mass_properties(*parts)):
            self.assertEqual(p.mass, direct.mass)
            assert_array_equal(p.centroid, direct.centroid)
            assert_array_equal(p.inertia, direct.inertia)
        with self.assertRaises(ValueError):
            combine_mass_properties()
        with self.assertRaises(TypeError):
            combine_mass_properties(parts[0], 1)

    def test_part_placement(self):
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        t = [1, 2, 3]
        p = solid_mass_properties(solid((TETRA, OUTWARD)))
        r = p.placed(rot, t)
        q = solid_mass_properties(solid((TETRA @ rot.T + t, OUTWARD)))
        assert_array_equal(r.centroid, q.centroid)
        assert_array_equal(r.inertia, q.inertia)
        far = r.placed(translation=[2**60, 0, 0]).placed(translation=[-(2**60), 0, 0])
        assert_array_equal(far.centroid, q.centroid)
        assert_array_equal(far.inertia, q.inertia)
        mirror = p.placed(np.diag([-1, 1, 1]))
        assert_array_equal(mirror.centroid, [-0.25, 0.25, 0.25])
        for matrix in (2 * np.eye(3), np.ones((3, 2)), np.full((3, 3), np.nan)):
            with self.assertRaisesRegex(ValueError, "rotation"):
                p.placed(matrix)

    def test_sheet(self):
        mesh = whole(plane()).tessellate()
        for view in (mesh, check_shell(mesh.vertices, mesh.triangles)):
            p = facet_mass_properties(view, density=12)
            self.assertEqual(p.mass, 12)
            assert_array_equal(p.centroid, [0.5, 0.5, 0])
            assert_array_equal(p.inertia, np.diag([1, 1, 2]))
        from dataclasses import replace

        with self.assertRaisesRegex(ValueError, "truncated"):
            facet_mass_properties(replace(mesh, truncated=True))

    def test_sheet_includes_cavities(self):
        s = solid(cube(2), cube(1))
        p = facet_mass_properties(s)
        self.assertEqual(p.mass, 120)
        assert_array_equal(p.centroid, [0, 0, 0])
        self.assertEqual(solid_mass_properties(s).mass, 56)

    def test_per_face_density(self):
        xyz = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        shell = check_shell(xyz, [[0, 1, 2], [2, 1, 3]])
        p = facet_mass_properties(shell, density=[2, 6])
        self.assertEqual(p.mass, 4)
        assert_array_equal(p.centroid, [7 / 12, 7 / 12, 0])
        q = combine_mass_properties(
            *(
                facet_mass_properties(check_shell(xyz[t], [[0, 1, 2]]), density=rho)
                for t, rho in zip(shell.triangles, (2, 6), strict=True)
            )
        )
        assert_array_equal(p.inertia, q.inertia)
        for bad in ([1], [1, -2], [1, np.nan]):
            with self.assertRaisesRegex(ValueError, "density"):
                facet_mass_properties(shell, density=bad)
