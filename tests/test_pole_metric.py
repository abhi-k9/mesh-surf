"""Bernstein control of tangent motion."""

import unittest

import numpy as np

if __package__:
    from .test_pole import cage
else:
    from test_pole import cage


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

    def test_identity(self):
        from mesh_surf._pole_normals import _live, _tangents
        from mesh_surf._pole_stretch import transport

        s = cage()
        h = s._net((4, 2))[0, 0]
        d = h.copy()
        d[..., :3] = d[..., :3] @ np.diag([1, 2, 3])
        for i, j in np.ndindex(2, 2):
            nets = _tangents(*(x[:: 2 * i - 1, :: 2 * j - 1] for x in (h, d)))
            t = transport(*nets)
            self.assertEqual(t.shape, (11, 11, 3, 3))
            np.testing.assert_array_equal(t[~_live(t.shape[:2], (i, j))], 0)
            u, v, a, b = [x[3, 3] for x in nets]
            jac = np.cross(u, v)
            mat = np.outer(a, v) - np.outer(b, u)
            np.testing.assert_allclose(mat @ np.cross(jac, u), a * (jac @ jac), atol=1e-14)

    def test_cone(self):
        from mesh_surf._pole_stretch import radius

        rng = np.random.default_rng(1)
        M = rng.normal(size=(12, 3, 3))
        q = rng.uniform(0.3, 1.1, 12)
        r = radius(M, q, 0.0)
        weights = rng.random((60, 12))
        values = np.einsum("ki,imn->kmn", weights, M)
        self.assertTrue((np.linalg.norm(values, ord=2, axis=(1, 2)) <= r * (weights @ q)).all())
        q[4] = 0
        self.assertEqual(radius(M, q, 0), np.inf)

    def test_svd(self):
        from unittest.mock import patch

        from mesh_surf._pole_stretch import radius

        M = np.eye(3)[None]
        self.assertAlmostEqual(radius(M, np.ones(1), 0), 1)
        with patch("numpy.linalg.svd", side_effect=np.linalg.LinAlgError):
            self.assertAlmostEqual(radius(M, np.ones(1), 0), np.sqrt(3))

    def test_lengths(self):
        from mesh_surf import plan_control_moves
        from mesh_surf._motion import displacement
        from mesh_surf._pole_normals import relative_bound

        s = cage()
        m = plan_control_moves(s, {1: [0.01, 0.01, 0.01]}, relative=True)
        for f in (4, 5, 6):
            h, d = (x._net((f, 2))[0, 0] for x in (s, displacement(m)))
            low, high = relative_bound(h, d, (1, 1), stretch=True)[-2:]
            self.assertLess(high, 1.1)
            self.assertGreater(low, 0.9)
            x = 1 - np.geomspace(1e-5, 0.5, 20)
            for t in (0.3, 0.6, 1):
                r = m.deformation(f, x, x[:, None], fraction=t)
                self.assertGreaterEqual(r.min_stretch.min(), low)
                self.assertLessEqual(r.max_stretch.max(), high)

    def test_invalid(self):
        from mesh_surf._pole_normals import relative_bound

        h = cage()._net((4, 2))[0, 0]
        for value in (np.nan, np.inf, -1.0, 0.0, 1.7):
            d = h.copy()
            d[0, 0, 3] = value
            self.assertIsNone(relative_bound(h, d, (1, 1), stretch=True))
        z = np.ones_like(h)
        self.assertIsNone(relative_bound(z, z, (1, 1), stretch=True))
