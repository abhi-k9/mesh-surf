"""Physical tangent deformation."""

import unittest

import numpy as np

if __package__:
    pass
else:
    pass


class Checks(unittest.TestCase):
    def test_oblique(self):
        from mesh_surf._strain import _gradient

        u, v, a, b = np.array([[1, 2, 3], [2, 5, 6], [0, 1, -1], [2, 0, 3]], float)
        for scale in (1.0, 1e-140, 1.0e140):
            D, n = _gradient(u * scale, v / scale, a * scale, b / scale)
            for x, y in ((u, a), (v, b), (n, 0)):
                np.testing.assert_allclose(D @ x, y, atol=1.0e-13)
