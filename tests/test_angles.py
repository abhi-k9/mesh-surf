"""Angular quality of oriented trim triangles."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import (
    SplinePanel,
    assemble_shell,
    classify_solid,
    intersection_graph,
    synchronize_trims,
)

if __package__:
    from .test_creases import ridge
    from .test_shell import box
    from .test_spatial import bowl, plane
    from .test_sync import views, wall
    from .test_trim import whole
else:
    from test_creases import ridge
    from test_shell import box
    from test_spatial import bowl, plane
    from test_sync import views, wall
    from test_trim import whole


class AngleTests(unittest.TestCase):
    def test_off_center_ridge_and_position_only_pass(self):
        view = whole(ridge())
        self.assertIsNone(view.tessellate(chord_tolerance=1).max_corner_angle)
        coarse = view.tessellate(chord_tolerance=0.01, bounded=True, normals=True)
        self.assertGreater(coarse.max_corner_angle, 1)
        self.assertFalse(coarse.corner_angles.flags.writeable)
        aligned = view.tessellate(conform_creases=True, normals=True)
        self.assertLess(aligned.max_corner_angle, 1e-13)

    def test_orientation_storage_scale_and_small_angles(self):
        m = whole(bowl(0)).tessellate(chord_tolerance=0.2, normals=True)
        a, b, c = m.vertices[m.triangles].transpose(1, 0, 2)
        f = np.cross(b - a, c - a)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        expected = np.arccos(np.sum(m.corner_normals * f[:, None], axis=2))
        for scale in (1e-175, 1.0, 1e175):
            assert_allclose(
                replace(m, vertices=m.vertices * scale).corner_angles, expected, atol=1e-14
            )
        self.assertTrue(np.isinf(replace(m, vertices=m.vertices * 0).max_corner_angle))
        meshes, joins = box()
        tagged = []
        for part in meshes:
            a, b, c = part.vertices[part.triangles].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            tagged.append(replace(part, corner_normals=np.repeat(normals[:, None], 3, axis=1)))
        shell = assemble_shell(*tagged, joins=joins)
        self.assertTrue(shell.flipped.any())
        self.assertEqual(shell.max_corner_angle, 0.0)
        self.assertEqual(classify_solid(shell).max_corner_angle, 0.0)
        flat = tagged[0]
        tiny = flat.corner_normals.copy()
        tiny[..., 0] = 1e-14
        self.assertEqual(replace(flat, corner_normals=tiny).max_corner_angle, 1e-14)
        self.assertEqual(replace(flat, corner_normals=-flat.corner_normals).max_corner_angle, np.pi)

    def test_angle_and_chord_together(self):
        v = whole(bowl(0))
        original = v.tessellate(chord_tolerance=0.2)
        self.assertIsNone(original.max_normal_error)
        for bounded in (False, True):
            m = v.tessellate(chord_tolerance=0.2, normal_tolerance=0.2, bounded=bounded)
            self.assertFalse(m.truncated)
            self.assertFalse(m.normal_errors.flags.writeable)
            self.assertFalse(m.corner_normals.flags.writeable)
            self.assertGreater(len(m.triangles), len(original.triangles))
            self.assertLessEqual(m.max_normal_error, 0.2)
            self.assertTrue((m.normal_errors >= m.corner_angles.max(axis=1)).all())
            self.assertLessEqual(m.error_bound if bounded else m.max_error, 0.2)
        sharp = whole(ridge()).tessellate(normal_tolerance=1e-10, max_depth=0)
        self.assertFalse(sharp.truncated)
        self.assertEqual(len(sharp.crease_edges), 1)
        for bad in (0, -0.2, np.inf, np.nan, True, 4, [0.1]):
            with self.assertRaisesRegex(ValueError, "normal_tolerance"):
                v.tessellate(normal_tolerance=bad)

    def test_interior_failure_invisible_at_each_corner(self):
        s = SplinePanel(
            [[[i / 4, y, z] for y in (0, 1)] for i, z in enumerate((0, 0, 1, 0, 0))], degree=(4, 1)
        )
        view = whole(s)
        flat = view.tessellate(chord_tolerance=1, normals=True)
        self.assertEqual(flat.max_corner_angle, 0)
        for reason, options in (
            ("depth_limit", {"max_depth": 0}),
            ("triangle_limit", {"max_triangles": 2}),
        ):
            m = view.tessellate(chord_tolerance=1, normal_tolerance=0.3, **options)
            self.assertEqual(m.reason, reason)
            self.assertGreater(m.max_normal_error, 0.3)
            self.assertIsNone(m.corner_normals)
        passed = view.tessellate(chord_tolerance=1, normal_tolerance=0.3)
        self.assertFalse(passed.truncated)
        self.assertLessEqual(passed.max_normal_error, 0.3)

    def test_normal_rotation_refines_the_shared_chord_before_faces(self):
        curved = SplinePanel(
            [[[u / 2, y, z] for y in (0, 1)] for u, z in enumerate((0.2, -0.2, 0.2))], degree=(2, 1)
        )
        cutter = wall()
        graph = intersection_graph(curved, cutter, chord_tolerance=0.02)
        pair = views(curved, cutter, graph, (0.1, 0.1), (0.1, 0.1))
        options = {"normal_tolerance": 0.15, "gap_tolerance": 0.01, "chord_tolerance": 0.05}
        initial = len(graph.edges[0].spans[0])
        for bounded in (False, True):
            report = synchronize_trims(*pair, bounded=bounded, **options)
            self.assertFalse(report.issues)
            self.assertGreater(len(report.seams[0].vertices), initial)
            self.assertIs(report.first.vertices, report.second.vertices)
            for face in (report.first, report.second):
                self.assertLessEqual(face.max_normal_error, 0.15)
                self.assertLessEqual(face.max_corner_angle, 0.15)
                if bounded:
                    self.assertLessEqual(face.error_bound, 0.05)
            self.assertFalse(assemble_shell(report).issues)
        self.assertEqual(len(graph.edges[0].spans[0]), initial)
        for reason, kwargs in (
            ("segment_limit", {"max_segments": initial - 1}),
            ("mesh_limit", {"max_triangles": 30}),
        ):
            bad = synchronize_trims(*pair, **options, **kwargs)
            issue = bad.issues[0]
            self.assertEqual(issue.reason, reason)
            self.assertEqual(issue.side, "first")
            if reason == "segment_limit":
                self.assertGreater(issue.normal_turn, 0.15)
                self.assertLess(issue.error, 0.05)
                self.assertIsNone(issue.normal_error)
                self.assertIsNotNone(issue.chord)
            else:
                self.assertEqual(issue.mesh_reason, "triangle_limit")
                self.assertGreater(issue.normal_error, 0.15)
                self.assertIsNone(issue.normal_turn)
                self.assertEqual(issue.normal_chart, -1)
                self.assertIn(issue.normal_region, pair[0]._keep)
                self.assertEqual(np.shape(issue.normal_triangle), (3, 2))
                self.assertTrue(pair[0].contains(*np.mean(issue.normal_triangle, axis=0)))
            self.assertIsNone(bad.second)
            self.assertIsNone(bad.first)
        rev = views(
            cutter,
            curved,
            intersection_graph(cutter, curved, chord_tolerance=0.02),
            (0.1, 0.1),
            (0.1, 0.1),
        )
        failed = synchronize_trims(*rev, **options, max_triangles=30).issues[0]
        self.assertEqual(failed.side, "second")
        self.assertAlmostEqual(failed.normal_error, issue.normal_error)
        initial_failure = synchronize_trims(*pair, max_triangles=2).issues[0]
        self.assertEqual(initial_failure.mesh_reason, "initial_limit")
        self.assertIsNone(initial_failure.normal_triangle)
        with self.assertRaisesRegex(ValueError, "normal_tolerance"):
            synchronize_trims(*pair, normal_tolerance=-1)

    def test_closed_rim_with_stored_bounds_and_tight_angle(self):
        a, b = bowl(-0.04), plane()
        center = 0.33, 0.67
        pair = views(a, b, intersection_graph(a, b, chord_tolerance=0.005), center, center)
        result = synchronize_trims(
            *pair,
            normal_tolerance=0.05,
            gap_tolerance=0.01,
            chord_tolerance=0.05,
            max_depth=6,
            max_triangles=1000,
            bounded=True,
        )
        self.assertFalse(result.issues)
        for face, view in zip((result.first, result.second), result.views, strict=True):
            self.assertLessEqual(face.max_normal_error, 0.05)
            self.assertLessEqual(face.error_bound, 0.05)
            twice = np.linalg.det(face.uv[:, 1:] - face.uv[:, :1])
            self.assertTrue((twice > 0).all())
            self.assertAlmostEqual(twice.sum() / 2, view.regions[0].uv_area, places=12)
        shell = assemble_shell(result)
        self.assertTrue(shell.watertight)
        self.assertTrue(classify_solid(shell).valid)
