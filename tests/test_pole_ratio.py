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
