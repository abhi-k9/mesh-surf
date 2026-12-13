"""Local control invalidation for retained integration partitions."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, SurfaceIntegration, surface_properties


def grid():
    return SplinePanel([[[i, j, 0.0] for j in range(5)] for i in range(5)], degree=1)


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
