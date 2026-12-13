"""Higher-order integration against independently known areas."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, surface_area

if __package__:
    from .test_panel import cylinder
else:
    from test_panel import cylinder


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
