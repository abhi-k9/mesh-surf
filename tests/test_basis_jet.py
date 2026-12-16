"""Rational basis reconstruction through the second native derivatives."""

import unittest

import numpy as np

from mesh_surf import SplinePanel


class BasisTests(unittest.TestCase):
    def check(self, s, site, side="++"):
        jet = s.basis_derivatives(*site, side=side)
        controls = s.control_points
        rows = np.array(list(jet.values())).T
        np.testing.assert_allclose(rows.sum(axis=1), [1, 0, 0, 0, 0, 0], atol=5e-11)
        got = rows @ np.array([controls[i] for i in jet])
        np.testing.assert_allclose(got, s.derivatives(*site, side=side), atol=5e-11)
        for i, b in s.basis(*site, side=side).items():
            self.assertAlmostEqual(b, jet[i].value)
        return jet

    def test_panel_orders_and_endpoints(self):
        rng = np.random.default_rng(13)
        for degree in ((1, 1), (2, 3), (4, 2)):
            s = SplinePanel(
                rng.normal(size=(6, 5, 3)), weights=rng.uniform(0.5, 2, (6, 5)), degree=degree
            )
            for site in ((0, 0), (0.4, 0.71), (1, 1)):
                self.check(s, site)
            self.assertTrue(any(k.value == 0 and k.du != 0 for k in self.check(s, (0, 0)).values()))
