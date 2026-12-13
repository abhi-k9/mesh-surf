"""Native normal variation on rational panels and connected spline charts."""

import unittest

import numpy as np

from mesh_surf import normal_cone

if __package__:
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_spatial import sheet
else:
    from test_creases import ridge
    from test_panel import cylinder
    from test_spatial import sheet


class ConeTests(unittest.TestCase):
    def test_crease_limits_and_native_direction(self):
        s = ridge()
        left = normal_cone(s, (0, 0.37, 0, 1))
        right = normal_cone(s, (0.37, 1, 0, 1))
        self.assertTrue(left.regular and right.regular)
        self.assertLess(max(left.half_angle, right.half_angle), 1e-10)
        both = normal_cone(s, direction=(0, 0, 10))
        self.assertAlmostEqual(both.half_angle, np.arctan(1 / 0.37), places=11)
        self.assertEqual(both.axis, (0.0, 0.0, 1.0))

    def test_mesh_and_bad_windows(self):
        s = sheet()
        self.assertLess(normal_cone(s, chart=0).half_angle, 1e-10)
        with self.assertRaisesRegex(ValueError, "chart"):
            normal_cone(s)
        for bounds in ([0, 0, 0, 1], [-1, 1, 0, 1], [1, 2], [0, 1, 0, np.nan]):
            with self.assertRaisesRegex(ValueError, "bounds"):
                normal_cone(s, bounds, chart=0)

    def test_cylinder_converges_with_controlled_work(self):
        s = cylinder()
        stop = normal_cone(s, max_depth=8, target_angle=0.9)
        self.assertTrue(stop.regular)
        self.assertLessEqual(stop.half_angle, 0.9)
        self.assertGreaterEqual(stop.half_angle, np.pi / 4)
        self.assertEqual(stop.boxes_checked, 5)
        limited = normal_cone(s, max_depth=8, max_boxes=6)
        self.assertTrue(limited.budget_exhausted)
        self.assertEqual(limited.half_angle, stop.half_angle)
        deep = normal_cone(s, max_depth=3)
        self.assertLessEqual(deep.half_angle, stop.half_angle)
        self.assertGreaterEqual(deep.half_angle, np.pi / 4)
        for key, value in (("max_boxes", 0), ("max_depth", -1), ("target_angle", 4)):
            with self.assertRaisesRegex(ValueError, key):
                normal_cone(s, **{key: value})
