"""Full-domain angular checks on rational spline facets."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from mesh_surf import (
    SplinePanel,
    assemble_shell,
    classify_solid,
    intersection_graph,
    synchronize_trims,
)
from mesh_surf import _tessellate as tess
from mesh_surf._bounds import Bounds
from mesh_surf._cell_bounds import native_cells, overlaps
from mesh_surf._normal_bounds import _cone

if __package__:
    from .test_chart_batches import edited
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_shell import box
    from .test_spatial import bowl, plane
    from .test_sync import views
    from .test_trim import whole
else:
    from test_chart_batches import edited
    from test_creases import ridge
    from test_panel import cylinder
    from test_shell import box
    from test_spatial import bowl, plane
    from test_sync import views
    from test_trim import whole


def peak():
    z = (0, 0, 1 / 270, -1 / 360, 1 / 270, 0, 0)
    return SplinePanel([[[i / 6, v, h] for v in (0, 1)] for i, h in enumerate(z)], degree=(6, 1))


def cap():
    a, b = bowl(-0.04), plane()
    center = 0.33, 0.67
    return views(a, b, intersection_graph(a, b, chord_tolerance=0.005), center, center)


class NormalBoundTests(unittest.TestCase):
    def test_interior_peak(self):
        view = whole(peak())
        opts = {"normal_tolerance": 0.001, "chord_tolerance": 0.02}
        sampled = view.tessellate(**opts)
        self.assertLess(sampled.max_normal_error, 1e-14)
        self.assertIsNone(sampled.normal_bound)
        first = view.tessellate(**opts, bound_normals=True, max_depth=0)
        self.assertEqual(first.reason, "depth_limit")
        self.assertGreater(first.normal_bound, 0.00476)
        m = view.tessellate(**opts, bound_normals=True, bounded=True)
        self.assertFalse(m.truncated)
        self.assertLessEqual(m.normal_bound, 0.001)
        self.assertLessEqual(m.error_bound, 0.02)
        self.assertFalse(m.normal_bounds.flags.writeable)
        self.assertTrue((m.normal_bounds >= m.normal_errors).all())
        x = m.uv[..., 0]
        u = np.linspace(x.min(axis=1), x.max(axis=1), 43)
        slopes = u * (u - 1 / 3) * (u - 0.5) * (u - 2 / 3) * (u - 1)
        f = m.vertices[m.triangles]
        delta = f[:, 1:] - f[:, :1]
        n = np.cross(delta[:, 0], delta[:, 1])
        error = abs(np.arctan(slopes) + np.arctan2(n[:, 0], n[:, 2]))
        self.assertTrue((error <= m.normal_bounds).all())

    def test_crease_and_options(self):
        view = whole(ridge())
        m = view.tessellate(normal_tolerance=1e-9, bound_normals=True, max_depth=0)
        self.assertFalse(m.truncated)
        self.assertLess(m.normal_bound, 1e-9)
        with self.assertRaisesRegex(TypeError, "bound_normals"):
            view.tessellate(bound_normals=1)
        with self.assertRaisesRegex(ValueError, "normal_tolerance"):
            view.tessellate(bound_normals=True)

    def test_cone_respects_correlated_axial_and_transverse_extrema(self):
        center = np.array([[1.0, 0, 1.0]]) / np.sqrt(2)
        lo = np.array([[1.0, 0.0, 1.0]])
        hi = np.array([[2.0, 0.0, 1.0]])
        # Independent dot and cross extrema give atan(1/2).
        angle = _cone(Bounds(lo, hi), center)[0]
        self.assertAlmostEqual(angle, np.arctan(1 / 3), places=12)
        self.assertEqual(_cone(Bounds(lo, hi), -center)[0], np.pi)
        for candidate in (Bounds(-lo, hi), Bounds(hi, lo), Bounds(lo, hi * np.nan)):
            self.assertTrue(np.isinf(_cone(candidate, center)[0]))

    def test_virtual_children_bound_the_original_cylinder_chord(self):
        m = whole(cylinder()).tessellate(
            normal_tolerance=0.15, bound_normals=True, chord_tolerance=0.1, max_triangles=128
        )
        self.assertFalse(m.truncated)
        self.assertLessEqual(m.normal_bound, 0.15)
        self.assertTrue((m.corner_angles.max(axis=1) <= m.normal_bounds).all())

    def test_first_order_boxes_match_shared_position_cache(self):
        for s, charts, chart in ((cylinder(), None, -1), (edited()[0], [2], 2)):
            first = native_cells(s, charts, s._origin, second_order=False)[chart]
            full = native_cells(s, charts, s._origin)[chart]
            self.assertTrue(all(len(nets) == 3 for _, nets, _ in first))
            query = np.array([[0.32, 0.41]]), np.array([[0.6, 0.76]])
            for a, b in zip(overlaps(first, *query), overlaps(full, *query), strict=True):
                self.assertEqual(len(a[-1]), 3)
                for f, g in zip(a[-1], b[-1][:3], strict=True):
                    np.testing.assert_allclose(f.lo, g.lo, atol=1e-13)
                    np.testing.assert_allclose(f.hi, g.hi, atol=1e-13)

    def test_sync_requires_each_face_to_pass(self):
        pair = cap()
        options = {
            "chord_tolerance": 0.05,
            "gap_tolerance": 0.01,
            "normal_tolerance": 0.2,
            "bound_normals": True,
            "bounded": True,
        }
        report = synchronize_trims(*pair, **options)
        self.assertFalse(report.issues)
        self.assertAlmostEqual(
            report.normal_bound, max(report.first.normal_bound, report.second.normal_bound)
        )
        self.assertLessEqual(report.normal_bound, 0.2)
        bad = synchronize_trims(*pair, **options, max_depth=0)
        self.assertIsNone(bad.normal_bound)
        self.assertIsNone(bad.second)
        self.assertGreater(bad.issues[0].normal_bound, 0.2)

    def test_unchanged_triangles_reuse_angle_results(self):
        view = whole(peak())
        opts = {"normal_tolerance": 0.001, "bound_normals": True, "chord_tolerance": 0.02}
        original = tess._angle_pass

        def fresh(*args, **kwargs):
            return original(*args[:-1], (), **kwargs)

        with patch.object(tess, "_angle_pass", side_effect=fresh):
            baseline = view.tessellate(**opts)
        with patch.object(tess, "_angle_pass", wraps=original) as spy:
            m = view.tessellate(**opts)
        self.assertTrue(any(c.args[-1] and len(c.args[-1][0]) for c in spy.call_args_list))
        for key in ("triangles", "normal_bounds", "normal_errors", "corner_normals"):
            np.testing.assert_allclose(getattr(m, key), getattr(baseline, key), atol=1e-13)

    def test_joined_normals_include_the_actual_facet_turn(self):
        meshes, joins = box()
        tagged = [replace(m, normal_bounds=np.zeros(2)) for m in meshes]
        tagged[-1] = replace(tagged[-1], vertices=tagged[-1].vertices.copy())
        # Move just one corner to tilt the adjacent triangles.
        tagged[-1].vertices[0, 0] = 0.01
        shell = assemble_shell(*tagged, joins=joins, tolerance=0.011)
        self.assertGreaterEqual(shell.normal_bound, np.arctan(0.01))
        self.assertFalse(shell.normal_bounds.flags.writeable)
        self.assertIs(classify_solid(shell).normal_bounds, shell.normal_bounds)
        self.assertIsNone(assemble_shell(tagged[0], meshes[1]).normal_bound)
        with self.assertRaisesRegex(ValueError, "normal_bounds"):
            assemble_shell(replace(tagged[0], normal_bounds=[-1.0, 0.0]))

    def test_position_bounds_follow_only_moved_corners(self):
        meshes, joins = box()
        parts = [replace(m, error_bounds=np.full(2, 0.002)) for m in meshes]
        parts[-1].vertices[1, 0] = 0.01
        shell = assemble_shell(*parts, joins=joins, tolerance=0.011)
        self.assertAlmostEqual(shell.error_bound, 0.012)
        self.assertEqual(np.count_nonzero(shell.error_bounds > 0.002), 1)
        self.assertFalse(shell.error_bounds.flags.writeable)
        self.assertEqual(classify_solid(shell).error_bound, shell.error_bound)
        self.assertTrue((parts[-1].error_bounds == 0.002).all())
        self.assertIsNone(assemble_shell(*meshes).error_bound)

    def test_directions_are_oriented_and_scale_independent(self):
        m = whole(ridge()).tessellate(bound_normals=True, normal_tolerance=0.01)
        axis = [0.0, 0.0, 1.0]
        ranges = m.normal_angle_bounds(axis)
        self.assertFalse(ranges.flags.writeable)
        for scale in (1e-250, 1e250):
            np.testing.assert_allclose(m.normal_angle_bounds(np.array(axis) * scale), ranges)
        angles = np.arccos(m.corner_normals[:, :, 2])
        self.assertTrue((angles >= ranges[:, :1]).all() and (angles <= ranges[:, 1:]).all())
        for bad in ([0, 0, 0], [0, np.inf, 1], [0, 1], 1j):
            with self.assertRaisesRegex(ValueError, "direction"):
                m.normal_angle_bounds(bad)
        self.assertIsNone(whole(ridge()).tessellate(chord_tolerance=1).normal_angle_bounds(axis))
