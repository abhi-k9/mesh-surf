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

    def test_shear(self):
        from mesh_surf._strain_bounds import _eigenvalues

        a, b = _eigenvalues(tuple(map(self.box, [1, 0, 1, 1])), tuple(map(self.box, [0, 1, 1])))
        self.assertAlmostEqual(b[0], (1 + np.sqrt(5)) / 2)
        self.assertAlmostEqual(a[0], (1 - np.sqrt(5)) / 2)

    def test_interior(self):
        from mesh_surf._strain_bounds import stretches

        a, b = stretches(*map(self.box, [[1, 0, 0], [0, 1, 0], [-1, 1, 0], [-1, -1, 0]]))
        self.assertAlmostEqual(a[0], np.sqrt(0.5))
        self.assertAlmostEqual(b[0], 1)

    def test_expansion(self):
        from mesh_surf._strain_bounds import stretches

        a, b = stretches(*map(self.box, [[1, 0, 0], [0, 1, 0], [4, 0, 0], [0, 0.1, 0]]))
        self.assertAlmostEqual(a[0], 1)
        self.assertAlmostEqual(b[0], 5)

    def test_svd(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._strain_bounds import stretches

        rng = np.random.default_rng(92)
        x = rng.normal(size=(4, 128, 3))
        u, v, a, b = x
        lo, hi = stretches(*(Bounds(z, z) for z in x))
        U = np.stack((u, v), axis=-1)
        A = np.stack((a, b), axis=-1)
        dual = np.linalg.pinv(U)
        for t in np.linspace(0, 1, 51):
            s = np.linalg.svd((U + t * A) @ dual, compute_uv=False)
            self.assertTrue(np.all(lo <= s[:, 1] + 1e-13))
            self.assertTrue(np.all(s[:, 0] <= hi + 1e-13))
