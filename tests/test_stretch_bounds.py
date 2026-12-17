"""Regional length ratios."""

import unittest

import numpy as np

if __package__:
    pass
else:
    pass


class Checks(unittest.TestCase):
    @staticmethod
    def box(x):
        from mesh_surf._bounds import Bounds

        a = np.array([x], dtype=float)
        return Bounds(a, a)

    def test_metric(self):
        from mesh_surf._strain_bounds import _eigenvalues

        a, b = _eigenvalues(
            tuple(map(self.box, [4, 0, 0.25, 1])), tuple(map(self.box, [1, 0, -0.125]))
        )
        self.assertAlmostEqual(a[0], -0.5)
        self.assertAlmostEqual(b[0], 0.25)
