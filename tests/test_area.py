"""Area checks on rational splines, native windows and control cages."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, surface_area

if __package__:
    from .test_creases import ridge
    from .test_spatial import sheet
else:
    from test_creases import ridge
    from test_spatial import sheet


class AreaTests(unittest.TestCase):
    def contains(self, result, value):
        self.assertLessEqual(result.lower, value)
        self.assertGreaterEqual(result.upper, value)

    def test_native_window_translation_and_orientation(self):
        s = SplinePanel(
            [[[x + 2**40, y, z] for x, z in ((0, 0), (3, 4))] for y in (0, 2)],
            degree=1,
            knots=([-3, -3, 7, 7], [10, 10, 11, 11]),
        )
        r = surface_area(s, (-1, 4, 10, 10.5))
        self.contains(r, 2.5)
        self.assertLess(r.width, 1e-10)
        self.contains(surface_area(sheet(), chart=0), 1.0)
        with self.assertRaisesRegex(ValueError, "bounds"):
            surface_area(s, (0, 1, 0, 1))

    def test_crease_counts_both_sides(self):
        result = surface_area(ridge())
        self.contains(result, np.hypot(1, 0.37) + np.hypot(1, 0.63))
        self.assertEqual(result.elements_checked, 2)
        self.assertLess(result.width, 1e-10)
