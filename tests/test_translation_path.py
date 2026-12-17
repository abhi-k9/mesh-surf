"""Analytic control group paths."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    @staticmethod
    def plane():
        return InfluenceField(grid(2), [2, 3]).translation_sites(0.3, 0.5)

    def test_rates(self):
        sites = self.plane()
        ds = np.array([[0.2, 1, -1], [-1, 0, 0.1]])
        p, q = sites._rates(ds)
        np.testing.assert_allclose(p, ds[:, 0])
        np.testing.assert_allclose(q, abs(ds[:, 2]))
        np.testing.assert_allclose(np.hypot(1 + p, q), sites.response(ds).area_ratio)
