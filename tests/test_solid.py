"""Containment, parity, trim provenance and material volume regressions."""

import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np
from numpy.testing import assert_array_equal

from mesh_surf import (
    SolidBody,
    assemble_shell,
    check_shell,
    classify_solid,
    intersection_graph,
    synchronize_trims,
)

if __package__:
    from .test_shell import OUTWARD, TETRA, box, torus
    from .test_spatial import bowl, plane
    from .test_sync import views
else:
    from test_shell import OUTWARD, TETRA, box, torus
    from test_spatial import bowl, plane
    from test_sync import views


def cube(r, center=(0, 0, 0)):
    points = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
    sides = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]]
    faces = np.array(sides)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return points * r + center, faces


def combine(*meshes):
    points, triangles = [], []
    count = 0
    for xyz, tri in meshes:
        points.append(xyz)
        triangles.append(tri + count)
        count += len(xyz)
    return check_shell(np.vstack(points), np.vstack(triangles))


class SolidTests(unittest.TestCase):
    def accepted(self, shell):
        result = classify_solid(shell)
        self.assertTrue(result.valid, result.reason)
        self.assertIs(result.shell, shell)
        self.assertTrue(result.intersections.clear)
        self.assertEqual(len(result.boundaries), len(shell.components))
        self.assertGreater(result.volume, 0)
        self.assertFalse(result.triangles.flags.writeable or result.flipped.flags.writeable)
        for i, boundary in enumerate(result.boundaries):
            self.assertEqual(boundary.component, i)
            self.assertEqual(boundary.cavity, boundary.signed_volume < 0)
            rows = shell.components[i].faces
            self.assertTrue((result.flipped[rows] == boundary.cavity).all())
            expected = shell.triangles[rows]
            if boundary.cavity:
                expected = expected[:, ::-1]
            assert_array_equal(result.triangles[rows], expected)
            if boundary.parent is None:
                self.assertEqual(boundary.depth, 0)
            else:
                parent = result.boundaries[boundary.parent]
                self.assertIn(i, parent.children)
                self.assertEqual(boundary.depth, parent.depth + 1)
        return result

    def rejected(self, shell, reason, **options):
        result = classify_solid(shell, **options)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, reason)
        self.assertFalse(result.boundaries or result.bodies)
        for attr in ("volume", "triangles", "uv", "flipped"):
            self.assertIsNone(getattr(result, attr))
        return result

    def test_single_component_and_unused_vertex(self):
        s = check_shell(np.vstack((TETRA, [1e100, 0, 0])), OUTWARD[:, ::-1])
        result = self.accepted(s)
        self.assertTrue(s.flipped.all())
        self.assertFalse(result.flipped.any())
        self.assertIsNone(result.uv)
        self.assertIs(result.vertices, s.vertices)
        self.assertEqual(result.bodies, (SolidBody(0, (), 1 / 6),))
        self.assertEqual(result.volume, 1 / 6)

    def test_cavity_island_siblings_and_disjoint_body(self):
        s = combine(
            cube(3, (-5, 0, 0)),
            cube(2, (5, 0, 0)),
            cube(10),
            cube(1, (-5, 0, 0)),
            cube(1, (14, 0, 0)),
        )
        r = self.accepted(s)
        self.assertEqual([b.parent for b in r.boundaries], [2, 2, None, 0, None])
        self.assertEqual([b.depth for b in r.boundaries], [1, 1, 0, 2, 0])
        self.assertEqual([b.signed_volume for b in r.boundaries], [-216, -64, 8000, 8, 8])
        self.assertEqual(
            r.bodies, (SolidBody(2, (0, 1), 7720), SolidBody(3, (), 8), SolidBody(4, (), 8))
        )
        self.assertEqual(r.volume, 7736)

    def test_many_levels_shuffled(self):
        rng = np.random.default_rng(438)
        radii = rng.permutation(np.arange(1, 33))
        r = self.accepted(combine(*(cube(radius) for radius in radii)))
        self.assertEqual([b.depth for b in r.boundaries], (32 - radii).tolist())
        self.assertEqual(len(r.bodies), 16)
        self.assertEqual(r.volume, sum((-1) ** i * (2 * i) ** 3 for i in range(1, 33)))

    def test_shell_inside_torus_tube_and_in_its_hole(self):
        tor = torus(24, 12)
        s = combine(tor, cube(0.125), cube(0.125, (2, 0, 0)), cube(5))
        r = self.accepted(s)
        # The torus is a cavity in the large box. Its central hole remains
        # material, so the two small cubes have different roles.
        self.assertEqual([b.parent for b in r.boundaries], [3, 3, 0, None])
        self.assertEqual([b.cavity for b in r.boundaries], [True, True, False, False])
        self.assertAlmostEqual(r.volume, 1000 - s.components[0].volume)

    def test_nested_tori_and_body_through_the_hole(self):
        points, faces = torus(24, 12)
        u = np.repeat(np.arange(24) * np.pi / 12, 12)
        centers = 2 * np.column_stack((np.cos(u), np.sin(u), np.zeros_like(u)))
        small = centers + 0.4 * (points - centers)
        s = combine((small, faces), cube([0.2, 0.2, 2]), (points, faces))
        r = self.accepted(s)
        self.assertEqual([b.parent for b in r.boundaries], [2, None, None])
        self.assertAlmostEqual(r.volume, 0.84 * s.components[2].volume + 0.64)

    def test_exact_ray_through_projected_vertex_and_diagonal(self):
        # Origin is the first child vertex. A vertical ray hits the apex of
        # the octahedron and the diagonal of the top of the enclosing cube.
        points = 3 * np.vstack((np.eye(3), -np.eye(3)))
        ring = [0, 1, 3, 4]
        faces = np.array([[i, ring[(k + 1) % 4], j] for k, i in enumerate(ring) for j in (2, 5)])
        for order in (faces, faces[::-1, ::-1]):
            r = self.accepted(combine((TETRA, OUTWARD), (points, order), cube(4)))
            self.assertEqual([b.parent for b in r.boundaries], [1, 2, None])
            self.assertEqual(r.volume, 512 - 36 + 1 / 6)

    def test_tangent_ray_at_inner_torus_rim(self):
        # The upward ray through the probe grazes the innermost ring vertex.
        probe = (TETRA * 0.01 + [1, 0, -0.75], OUTWARD)
        for sides in (8, 16, 32):
            r = self.accepted(combine(torus(24, sides), probe))
            self.assertEqual([b.parent for b in r.boundaries], [None, None])

    def test_one_ulp_thin_wall_uses_unrounded_volumes(self):
        outer = 0.85
        inner = float(np.nextafter(outer, 0))
        r = self.accepted(combine(cube(outer), cube(inner)))
        exact = float(8 * (Fraction(outer) ** 3 - Fraction(inner) ** 3))
        self.assertEqual(r.volume, exact)
        self.assertEqual(r.bodies[0].volume, exact)
        self.assertNotEqual(sum(b.signed_volume for b in r.boundaries), exact)

    def test_independent_winding_and_large_translation(self):
        rng = np.random.default_rng(568)
        s = combine(cube(4), cube(3), cube(1))
        for scale in (2.0**-300, 1.0, 2.0**300):
            tri = rng.permutation(s.triangles)
            tri[::2] = tri[::2, ::-1]
            transform = np.array([[2, 0, 0], [1, -3, 0], [1, 2, 1]])
            xyz = scale * (s.vertices @ transform + [2**45, -(2**44), 2**43])
            r = self.accepted(check_shell(xyz, tri))
            self.assertEqual(r.volume, (512 - 216 + 8) * 6 * scale**3)
            self.assertEqual(sorted(b.depth for b in r.boundaries), [0, 1, 2])

    def test_cavity_orientation_preserves_uv_and_input(self):
        meshes, joins = box()
        inset = [replace(m, vertices=0.25 + 0.5 * m.vertices) for m in meshes]
        inside = [((a + 6, x), (b + 6, y)) for (a, x), (b, y) in joins]
        s = assemble_shell(*meshes, *inset, joins=joins + inside)
        before = s.triangles.copy(), s.uv.copy()
        r = self.accepted(s)
        self.assertFalse(r.uv.flags.writeable)
        self.assertEqual(r.volume, 0.875)
        self.assertEqual(r.bodies, (SolidBody(0, (1,), 0.875),))
        for i in range(12):
            rows = s.sources == i
            uv = s.uv[rows]
            assert_array_equal(r.uv[rows], uv if i < 6 else uv[:, ::-1])
        a, b, c = r.vertices[r.triangles].transpose(1, 0, 2)
        signs = np.einsum("ij,ij->i", a - 0.5, np.cross(b - a, c - a))
        assert_array_equal(signs < 0, s.sources >= 6)
        assert_array_equal(s.triangles, before[0])
        assert_array_equal(s.uv, before[1])

    def test_synchronized_trim_inside_an_assembled_box(self):
        a, b = bowl(-0.04), plane()
        cut = intersection_graph(a, b, chord_tolerance=0.005)
        pair = synchronize_trims(
            *views(a, b, cut, (0.33, 0.67), (0.33, 0.67)),
            gap_tolerance=0.0005,
            chord_tolerance=0.004,
        )
        meshes, joins = box()
        outer = [replace(m, vertices=3 * m.vertices - 1) for m in meshes]
        s = assemble_shell(*outer, pair, joins=joins)
        r = self.accepted(s)
        self.assertEqual(r.bodies[0].cavities, (1,))
        self.assertAlmostEqual(r.volume, 27 - s.components[1].volume)
        for source, view in enumerate(pair.views, start=len(outer)):
            rows = s.sources == source
            self.assertTrue(r.flipped[rows].all())
            u, v = r.uv[rows].transpose(2, 0, 1)
            np.testing.assert_allclose(
                view.point(u, v), r.vertices[r.triangles[rows]], atol=1e-8, rtol=0
            )

    def test_open_and_pinched_shells_skip_interference(self):
        opened = check_shell(TETRA, OUTWARD[:-1])
        pinched = check_shell(
            np.vstack((TETRA, -TETRA[1:])), np.vstack((OUTWARD, np.array([0, 4, 5, 6])[OUTWARD]))
        )
        for s in (opened, pinched):
            self.assertIsNone(self.rejected(s, "not_watertight").intersections)

    def test_touching_crossing_coincident_and_self_contact(self):
        for shift in ((2, 2, 2), (2, 2, 0), (2, 0, 0), (0.25, 0.25, 0.25), (0, 0, 0)):
            s = combine(cube(1), cube(1, shift), cube(1, (10, 0, 0)))
            self.assertTrue(s.watertight)
            self.assertTrue(self.rejected(s, "interference").intersections.contacts)
        v = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 2], [1.5, 0, 1]]
        f = [[i, (i + 1) % 4, j] for j in [4, 5] for i in range(4)]
        self.rejected(check_shell(v, f), "interference")

    def test_search_budget_and_input(self):
        s = check_shell(TETRA, OUTWARD)
        for limit in (0, 5):
            failed = self.rejected(s, "pair_limit", max_pairs=limit)
            self.assertTrue(failed.intersections.truncated)
            self.assertEqual(failed.intersections.pairs_checked, limit)
        self.assertTrue(classify_solid(s, max_pairs=6).valid)
        with self.assertRaises(TypeError):
            classify_solid(TETRA)
        for n in (-1, 1.2, np.inf):
            with self.assertRaises(ValueError):
                classify_solid(s, max_pairs=n)

    def test_volume_range_failure(self):
        s = combine(cube(2.5e102), cube(2.5e102, (1e103, 0, 0)))
        self.assertTrue(s.watertight)
        self.rejected(s, "indeterminate_volume")
