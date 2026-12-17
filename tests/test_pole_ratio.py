"""Time-correlated principal stretch ratios."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_width(self):
        from mesh_surf._affine_path import _spectrum

        L = np.eye(3) * 4
        t, lo, hi, width = _spectrum(L, 4, spread=True)
        np.testing.assert_allclose(width, 0)
        self.assertTrue(np.all(hi > lo))
        self.assertEqual(len(t), 5)

    def test_distortion(self):
        from mesh_surf._affine_path import time_bounds

        for s in (0.4, 1.0, 3.0):
            low, high, k = time_bounds((s - 1) * np.eye(3), 0.001, 1.0e-12, aspect=True)
            self.assertGreaterEqual(k, (s + 0.001) / (s - 0.001))
            self.assertLess(k, 1.006)
            self.assertTrue(np.all(low <= high))
