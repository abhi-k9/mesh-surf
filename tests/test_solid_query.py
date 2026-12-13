"""Batched model-space locations, distances and source addresses."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import assemble_shell, check_shell, classify_solid, query_solid
from mesh_surf._projection import project

if __package__:
    from .test_g2 import cube as cage
    from .test_shell import OUTWARD, TETRA, box, torus
    from .test_solid import combine, cube
    from .test_trim import whole
else:
    from test_g2 import cube as cage
    from test_shell import OUTWARD, TETRA, box, torus
    from test_solid import combine, cube
    from test_trim import whole


def solid(*meshes):
    result = classify_solid(combine(*meshes))
    assert result.valid, result.reason
    return result


class SolidQueryTests(unittest.TestCase):
    def checked(self, s, points):
        result = query_solid(s, points)
        shape = np.shape(points)[:-1]
        self.assertEqual(result.closest.shape, shape + (3,))
        self.assertEqual(result.barycentric.shape, shape + (3,))
        for values in (result.signed_distance, result.faces, result.components, result.location):
            self.assertEqual(values.shape, shape)
        for field in vars(result).values():
            if field is not None:
                self.assertFalse(field.flags.writeable)
        bary = result.barycentric
        self.assertTrue((bary >= 0).all())
        assert_allclose(bary.sum(axis=-1), 1, rtol=1e-15)
        triangle = s.vertices[s.triangles[result.faces]]
        assert_allclose(np.einsum("...i,...ij->...j", bary, triangle), result.closest, atol=2e-14)
        assert_allclose(
            abs(result.signed_distance),
            np.hypot.reduce(points - result.closest, axis=-1),
            atol=2e-14,
        )
        for i, c in enumerate(s.shell.components):
            self.assertTrue(np.isin(result.faces[result.components == i], c.faces).all())
        return result

    def test_unsigned_source_enclosures(self):
        meshes, joins = box()
        s = classify_solid(
            assemble_shell(
                *[replace(m, error_bounds=np.full(2, 0.01)) for m in meshes], joins=joins
            )
        )
        pts = np.array([[[0.5, 0.5, 0.5], [0.5, 0.5, 1], [0.5, 0.5, 2]]])
        r = self.checked(s, pts)
        assert_allclose(
            r.source_distance_bounds, [[[0.49, 0.51], [0, 0.01], [0.99, 1.01]]], atol=1e-15
        )
        self.assertEqual(query_solid(s, pts[0, 0]).source_distance_bounds.shape, (2,))
        self.assertEqual(query_solid(s, pts[:0]).source_distance_bounds.shape, (0, 3, 2))
        self.assertIsNone(query_solid(solid(cube(1)), pts).source_distance_bounds)

    def test_source_bounds_use_competing_and_distant_displacements(self):
        meshes, joins = box()
        # A large bound on the bottom should not contaminate a nearby
        # query over the top, but does affect the middle of the box.
        parts = [
            replace(m, error_bounds=np.full(2, 0.3 if i == 0 else 0.01))
            for i, m in enumerate(meshes)
        ]
        s = classify_solid(assemble_shell(*parts, joins=joins))
        r = query_solid(s, [[0.5, 0.5, 1.2], [0.5, 0.5, 0.55]])
        assert_allclose(r.source_distance_bounds[:, 0], [0.19, 0.25], atol=1e-12)
        assert_allclose(r.source_distance_bounds[:, 1], [0.21, 0.46], atol=1e-12)
        self.assertTrue((r.sources == 1).all())

    def test_facet_normals_follow_material_winding_and_selected_bounds(self):
        s = solid(cube(2), cube(1))
        hit = self.checked(s, np.array([[0.9, 0, 0], [2.1, 0, 0]]))
        assert_allclose(hit.facet_normals, [[-1, 0, 0], [1, 0, 0]], atol=1e-14)
        self.assertIsNone(hit.source_normal_bounds)
        meshes, joins = box()
        tagged = [replace(m, normal_bounds=np.full(2, 0.01 * i)) for i, m in enumerate(meshes)]
        s = classify_solid(assemble_shell(*tagged, joins=joins))
        r = self.checked(s, np.array([0.5, 0.5, 1.2]))
        self.assertAlmostEqual(r.source_normal_bounds, 0.01)
        np.testing.assert_allclose(r.normal_angle_bounds([0, 0, 1]), [0, 0.01], atol=1e-13)
        np.testing.assert_allclose(
            s.normal_angle_bounds([0, 0, 1])[r.faces], r.normal_angle_bounds([0, 0, 1])
        )
        assert_allclose(r.facet_normals, [0, 0, 1])
        self.assertEqual(query_solid(s, np.empty((0, 3))).facet_normals.shape, (0, 3))

    def test_nested_layers_and_face_ties(self):
        s = solid(cube(5), cube(3), cube(1))
        x = [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6]
        r = self.checked(s, np.array([[i, 0, 0] for i in x]))
        assert_array_equal(
            r.location,
            [
                "material",
                "boundary",
                "void",
                "void",
                "void",
                "boundary",
                "material",
                "material",
                "material",
                "boundary",
                "exterior",
            ],
        )
        assert_array_equal(r.signed_distance, [-1, 0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5, 0, 1])
        assert_array_equal(r.components, [2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(r.faces[0], 24)
        self.assertTrue(all(v is None for v in (r.uv, r.charts, r.regions, r.sources)))

    def test_single_point_and_empty_grid(self):
        s = solid((TETRA, OUTWARD))
        r = self.checked(s, [0.25, 0.25, -0.5])
        self.assertEqual(r.location, "exterior")
        self.assertEqual(r.signed_distance, 0.5)
        self.assertEqual(r.faces, 0)
        assert_array_equal(r.barycentric, [0.5, 0.25, 0.25])
        self.checked(s, np.empty((2, 0, 3)))

    def test_vertices_edges_and_face_interior(self):
        s = solid((TETRA, OUTWARD))
        points = [
            [0, 0, 0],
            [0.5, 0.5, 0],
            [0.25, 0.25, 0.5],
            [-1, -1, -1],
            [0.5, -1, -1],
            [1, 1, 1],
            [0.125, 0.25, 0.25],
        ]
        r = self.checked(s, np.array(points))
        assert_array_equal(r.location, ["boundary"] * 3 + ["exterior"] * 3 + ["material"])
        assert_allclose(
            r.signed_distance, [0, 0, 0, np.sqrt(3), np.sqrt(2), 2 / np.sqrt(3), -0.125]
        )
        assert_allclose(r.closest[3:], [[0, 0, 0], [0.5, 0, 0], [1 / 3] * 3, [0, 0.25, 0.25]])
        assert_array_equal(r.faces, [0, 0, 3, 0, 0, 3, 2])

    def test_grid_against_analytic_box(self):
        s = solid(cube([1, 2, 3]))
        points = np.random.default_rng(744).uniform(-4, 4, (17, 21, 3))
        points = points.transpose(1, 0, 2)
        r = self.checked(s, points)
        delta = abs(points) - [1, 2, 3]
        exact = np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
        assert_allclose(r.signed_distance, exact, atol=2e-15, rtol=1e-15)
        assert_array_equal(r.location, np.where(exact < 0, "material", "exterior"))

    def test_nearest_cavity_edges_and_corners(self):
        s = solid(cube(4), cube(1))
        r = self.checked(
            s, np.array([[1.25, 1.25, 0], [1.5, 1.5, 1.5], [1, 1, 1], [1, 1, 0], [0.75, 0.75, 0]])
        )
        assert_array_equal(r.location, ["material", "material", "boundary", "boundary", "void"])
        assert_allclose(r.signed_distance, [-np.sqrt(2) / 4, -np.sqrt(3) / 2, 0, 0, 0.25])
        assert_array_equal(r.components, [1] * 5)

    def test_torus_hole_and_separate_body(self):
        s = solid(torus(24, 12), cube([0.2, 0.2, 2]))
        r = self.checked(s, np.array([[0, 0, 0], [0.5, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]]))
        assert_array_equal(r.location, ["material", "exterior", "material", "boundary", "exterior"])
        assert_allclose(r.signed_distance[[0, 1, 3, 4]], [-0.2, 0.3, 0, 1])
        assert_array_equal(r.components, [1, 1, 0, 0, 0])

    def test_torus_pruning_matches_all_triangles(self):
        s = solid(torus(11, 7))
        pts = np.random.default_rng(984).uniform(-3.5, 3.5, (42, 3))
        r = self.checked(s, pts)
        faces = s.vertices[s.shell.triangles].tolist()
        for i, p in enumerate(pts.tolist()):
            best = None
            for row, t in enumerate(faces):
                hit = project(t, p, row)
                if hit.precedes(best):
                    best = hit
            self.assertEqual(r.faces[i], best.face)

    def test_batch_boundaries_and_multiple_calls(self):
        s = solid(cube(1))
        values = np.array([[1, 1, 1], [2, 0.1, 0], [0, 0, 0], [1, 1, 0], [1.5, 1.5, 1.5]])
        expected = query_solid(s, values)
        ids = np.arange(8301) % len(values)
        r = query_solid(s, values[ids])
        for key in ("location", "signed_distance", "closest", "faces", "components", "barycentric"):
            assert_array_equal(getattr(r, key), getattr(expected, key)[ids])

    def test_thin_gap_and_one_step_from_boundary(self):
        lo = 1.0
        mid = float(np.nextafter(lo, 2))
        hi = float(np.nextafter(mid, 2))
        s = solid(cube(hi), cube(lo))
        p = np.array([[x, 0.5, 0] for x in (np.nextafter(lo, 0), lo, mid, hi, np.nextafter(hi, 2))])
        r = self.checked(s, p)
        assert_array_equal(r.location, ["void", "boundary", "material", "boundary", "exterior"])
        assert_array_equal(r.signed_distance, [(mid - lo) / 2, 0, lo - mid, 0, mid - lo])
        self.assertEqual(r.components[2], 0)

    def test_extreme_distances_and_translation(self):
        for scale in (2.0**-300, 1.0, 2.0**300):
            shift = np.array([2.0**43, -(2.0**44), 2.0**42]) * scale
            s = solid(cube(scale, shift))
            r = query_solid(
                s, np.array([[0, 0.5, 0], [0.25, 0.75, 1], [0.25, -3, 0]]) * scale + shift
            )
            assert_array_equal(r.signed_distance / scale, [-0.5, 0, 2])
            assert_array_equal(r.closest[2], shift + np.array([0.25, -1, 0]) * scale)
        s = solid((TETRA, OUTWARD))
        tiny = np.nextafter(0.0, 1.0)
        r = query_solid(s, [[0.25, 0.25, tiny], [0.25, 0.25, -tiny], [1e240, 0, 0]])
        assert_array_equal(r.signed_distance, [-tiny, tiny, 1e240])
        with self.assertRaisesRegex(ValueError, "distance"):
            query_solid(s, [1.7e308, 1.7e308, 0])

    def test_cavity_uv_and_deterministic_source_at_seams(self):
        meshes, joins = box()
        inset = [replace(m, vertices=0.25 + 0.5 * m.vertices) for m in meshes]
        other = [((i + 6, a), (j + 6, b)) for (i, a), (j, b) in joins]
        s = classify_solid(assemble_shell(*meshes, *inset, joins=joins + other))
        r = self.checked(
            s, np.array([[0.4, 0.5, 0.26], [0.3, 0.6, 0.24], [0.25, 0.25, 0.25], [0.0, 0.0, 0.0]])
        )
        assert_array_equal(r.sources, [6, 6, 6, 0])
        assert_array_equal(r.location, ["void", "material", "boundary", "boundary"])
        assert_allclose(r.uv, [[0.3, 0.5], [0.1, 0.7], [0, 0], [0, 0]], atol=1e-15)
        assert_array_equal(r.regions, np.zeros(4))
        assert_array_equal(r.charts, np.full(4, -1))
        assert_array_equal(s.flipped[r.faces], [True, True, True, False])

    def test_weighted_cage_recovers_native_chart_at_vertices(self):
        surface = cage()
        s = classify_solid(assemble_shell(whole(surface).tessellate(chord_tolerance=0.008)))
        r = self.checked(s, s.vertices[::5])
        self.assertTrue((r.location == "boundary").all())
        self.assertEqual(set(r.charts), set(range(6)))
        for chart in np.unique(r.charts):
            rows = r.charts == chart
            u, v = r.uv[rows].T
            assert_allclose(surface.point(int(chart), u, v), r.closest[rows], atol=1e-12)

    def test_invalid_solid_and_point_arguments(self):
        s = solid(cube(1))
        with self.assertRaises(TypeError):
            query_solid(s.shell, [0, 0, 0])
        with self.assertRaises(ValueError):
            query_solid(classify_solid(check_shell(TETRA, OUTWARD[:3])), [0, 0, 0])
        for p in (1, [], [0, 1], [[0, 0, 0, 0]], [np.nan, 1, 2], [3, 2, np.inf], [1j, 2, 3]):
            with self.assertRaises(ValueError):
                query_solid(s, p)
