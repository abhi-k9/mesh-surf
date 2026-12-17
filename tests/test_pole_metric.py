"""Bernstein control of tangent motion."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_mask(self):
        from mesh_surf._pole_normals import _live

        for i, j in np.ndindex(2, 2):
            live = _live((11, 11), (i, j))[:: 1 - 2 * i, :: 1 - 2 * j]
            self.assertEqual(live.sum(), 116)
            self.assertTrue(live[1, 1] and live[0, 3] and live[3, 0])
            self.assertFalse(live[:3, 0].any() or live[0, :3].any())

    def test_perturb(self):
        from mesh_surf._pole_normals import _collapsed

        h = np.ones((4, 4, 4))
        h[2, 2, 3] = np.nextafter(1.0, 2.0)
        self.assertFalse(_collapsed(h, (1, 1)))
        self.assertTrue(_collapsed(h, (0, 0)))

    def test_transport(self):
        from mesh_surf._bezier import bernstein
        from mesh_surf._pole_normals import _tangents
        from mesh_surf._pole_stretch import transport

        rng = np.random.default_rng(217)
        x, y = rng.random((2, 17))

        def sample(z):
            return np.einsum(
                "ni,nj,ij...->n...", bernstein(x, z.shape[0] - 1), bernstein(y, z.shape[1] - 1), z
            )

        for p, q in [(1, 1), (3, 3), (2, 4)]:
            h, d = rng.normal(size=(2, p + 1, q + 1, 4))
            h[..., 3] = d[..., 3] = rng.uniform(0.5, 1.5, size=h.shape[:2])
            nets = _tangents(h, d)
            u, v, a, b = map(sample, nets)
            ref = a[..., None] * v[:, None] - b[..., None] * u[:, None]
            np.testing.assert_allclose(sample(transport(*nets)), ref, atol=1e-12)
