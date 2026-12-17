"""Time subdivision of affine tangent maps."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_metric(self):
        from mesh_surf._affine_path import _metric_controls

        L = np.random.default_rng(212).normal(size=(3, 3))
        times, g, m = _metric_controls(L, 8)
        for x in (0, 0.17, 0.32, 1):
            t = times[:-1] + x / 8
            F = np.eye(3) + t[:, None, None] * L
            expected = F.swapaxes(1, 2) @ F
            np.testing.assert_allclose(
                g[:-1] * (1 - x) ** 2 + m * 2 * x * (1 - x) + g[1:] * x * x, expected, atol=1e-14
            )
