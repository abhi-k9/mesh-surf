"""Higher-order integration against independently known areas."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, surface_area

if __package__:
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_trim import whole
else:
    from test_creases import ridge
    from test_panel import cylinder
    from test_trim import whole


class CenteredTests(unittest.TestCase):
    def test_rational_arc(self):
        s = cylinder()
        opts = {"subdivision": "directional", "area_tolerance": 0.01, "max_elements": 200}
        r = surface_area(s, method="centered", **opts)
        self.assertTrue(r.converged)
        self.assertTrue(r.lower <= np.pi / 2 <= r.upper)
        self.assertFalse(surface_area(s, **opts).converged)
        with self.assertRaisesRegex(ValueError, "method"):
            surface_area(s, method="midpoint")

    def test_singular_fallback(self):
        fold = SplinePanel([[[x, y, 0.0] for y in (0, 1)] for x in (0, 1, 0)], degree=(2, 1))
        self.assertEqual(surface_area(fold, method="centered"), surface_area(fold))
        r = surface_area(fold, method="centered", area_tolerance=0.001)
        self.assertTrue(r.lower <= 1 <= r.upper)
        self.assertTrue(r.converged)

    def test_triangle_centers(self):
        trim = whole(cylinder())
        r = surface_area(trim, area_tolerance=0.1, method="centered", max_elements=200)
        self.assertTrue(r.converged)
        self.assertTrue(r.lower <= np.pi / 2 <= r.upper)
        self.assertFalse(surface_area(trim, area_tolerance=0.1, max_elements=200).converged)

    def test_crease_cut_or_full_range(self):
        exact = np.hypot(1, 0.37) + np.hypot(1, 0.63)
        trim = whole(ridge())
        for limit in (2, 4):
            r = surface_area(trim, area_tolerance=1e-8, method="centered", max_elements=limit)
            self.assertTrue(r.lower <= exact <= r.upper)
            self.assertEqual(r.elements_checked, limit)
            self.assertEqual(r.converged, limit == 4)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            surface_area(trim, max_elements=1)
