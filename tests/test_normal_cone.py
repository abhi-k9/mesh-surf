"""Native normal variation on rational panels and connected spline charts."""

import unittest

import numpy as np

from mesh_surf import normal_cone

if __package__:
    from .test_creases import ridge
    from .test_spatial import sheet
else:
    from test_creases import ridge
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
