"""Local control invalidation for retained integration partitions."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, SurfaceIntegration, surface_properties


def grid():
    return SplinePanel([[[i, j, 0.0] for j in range(5)] for i in range(5)], degree=1)


if __package__:
    from .test_spline_mesh import mixed
else:
    from test_spline_mesh import mixed


class EditTests(unittest.TestCase):
    def test_corner_move_and_weight(self):
        s = grid()
        plan = SurfaceIntegration(s)
        p = plan.measure()
        s.set_control_point(0, [0, 0, 0.4])
        s.set_weight(24, 1.1)
        self.assertEqual(plan.refresh(), 2)
        self.assertEqual(plan.work.elements_checked, p.elements_checked + 2)
        a, b = plan.measure(), surface_properties(s)
        self.assertEqual(a.area.width, b.area.width)
        np.testing.assert_array_equal(a.centroid.lower, b.centroid.lower)
        np.testing.assert_array_equal(a.inertia.upper, b.inertia.upper)

    def test_refresh_is_atomic(self):
        s = grid()
        plan = SurfaceIntegration(s)
        plan.measure()
        w = plan.work
        s.set_control_point(0, [0, 0, 0.25])
        with self.assertRaisesRegex(ValueError, "max_elements"):
            plan.refresh(max_elements=w.elements_checked)
        self.assertTrue(plan.stale)
        self.assertEqual(plan.work, w)
        self.assertEqual(plan.refresh(), 1)
        self.assertFalse(plan.stale)

    def test_remote_window(self):
        s = grid()
        plan = SurfaceIntegration(s, (0.5, 1, 0.5, 1))
        p = plan.measure()
        s.set_weight(0, 0.8)
        self.assertEqual(plan.refresh(), 0)
        self.assertEqual(plan.measure().area, p.area)

    def test_shared_mixed_cage_seam(self):
        s = mixed(corner_rule="g2")
        handle = s.insert_edge_point(1, 2)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.03])
        plan = SurfaceIntegration(s)
        before = plan.measure()
        s.set_weight(handle, 1.125)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.02])
        n = plan.refresh()
        self.assertTrue(0 < n < before.elements_checked)
        current = plan.measure()
        fresh = surface_properties(s)
        np.testing.assert_allclose(current.centroid.lower, fresh.centroid.lower, atol=1e-12)
        np.testing.assert_allclose(current.inertia.upper, fresh.inertia.upper, atol=1e-12)

    def test_cage_window_outside_edit(self):
        s = mixed()
        h = s.insert_face_point(1)
        plan = SurfaceIntegration(s, chart=0)
        before = plan.measure()
        s.set_control_point(h, [1, 0, 0.5])
        self.assertEqual(plan.refresh(), 0)
        self.assertEqual(plan.measure().area, before.area)

    def test_insert_while_measuring(self):
        s = grid()
        p = SurfaceIntegration(s)
        start = p.measure()
        s.plan_insertion(0.125, 0.125).apply()
        n = p.refresh()
        self.assertTrue(0 < n < start.elements_checked)
        now = p.measure()
        self.assertEqual(now.area.error_interval(16.0)[0], 0)
        self.assertGreater(p.work.active_elements, start.elements_checked)
        self.assertEqual(now.centroid.error_interval([2, 2, 0])[0], 0)
        self.assertEqual(now.inertia.error_interval(np.diag([64 / 3, 64 / 3, 128 / 3]))[0], 0)

    def test_enable_and_retire_crease(self):
        s = mixed()
        p = SurfaceIntegration(s)
        a = p.measure()
        h = s.set_crease(1, 2)
        self.assertTrue(0 < p.refresh() < a.elements_checked)
        b = p.measure()
        self.assertAlmostEqual(a.area.lower, b.area.lower)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.01])
        p.refresh()
        self.assertGreaterEqual(p.work.active_elements, a.elements_checked)
        s.set_crease(1, 2, False, tolerance=1.0)
        self.assertGreater(p.refresh(), 0)
        r = p.measure()
        self.assertLessEqual(r.area.lower, a.area.upper)
        self.assertGreaterEqual(r.area.upper, a.area.lower)

    def test_local_chart_segment(self):
        s = mixed()
        plan = SurfaceIntegration(s)
        plan.measure()
        keys = s.insert_segment(0, "u", 0.42).created
        s.set_weight(keys[0], 1.2)
        self.assertGreater(plan.refresh(), 0)
        r = plan.measure()
        fresh = surface_properties(s)
        self.assertAlmostEqual(r.area.width, fresh.area.width)
        np.testing.assert_allclose(r.centroid.lower, fresh.centroid.lower, atol=1e-12)

    def test_native_snapshot_scope(self):
        from unittest.mock import patch

        from mesh_surf import _area

        s = mixed()
        h = s.insert_face_point(1)
        plan = SurfaceIntegration(s)
        plan.measure()
        s.set_control_point(h, [1, 0, 0.5])
        with patch.object(_area, "native_cells", wraps=_area.native_cells) as rebuild:
            plan.refresh()
        self.assertEqual(rebuild.call_count, 1)
        self.assertEqual(set(rebuild.call_args.args[1]), set(s.control_charts(h)))
        self.assertLess(len(s.control_charts(h)), 7)
        p = plan.measure(area_tolerance=0.4)
        self.assertTrue(p.converged)
