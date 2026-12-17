"""Affine components of rational motion."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_skew(self):
        from mesh_surf._pole_stretch import skew

        u, v = np.random.default_rng(81).normal(size=(2, 34, 3))
        ref = u[..., None] * v[:, None] - v[..., None] * u[:, None]
        np.testing.assert_allclose(skew(np.cross(u, v)), ref)

    def test_dilation(self):
        from mesh_surf._pole_stretch import dilation, skew

        b = skew(np.eye(3))
        t = -0.4 * b
        t[0] *= 10
        self.assertAlmostEqual(dilation(t, b), -0.4)
