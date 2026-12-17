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

    def test_collapse(self):
        from mesh_surf._affine_path import affine_path

        self.assertEqual(affine_path(-2 * np.eye(3), 0, 1e-12, aspect=True)[2], np.inf)
        self.assertEqual(affine_path(np.full((3, 3), np.nan), 0, 1e-12, aspect=True)[2], np.inf)

    def test_scaled(self):
        from mesh_surf._pole_normals import relative_bound

        if __package__:
            from .test_pole import cage
        else:
            from test_pole import cage
        h = cage()._net((4, 2))[0, 0]
        d = h.copy()
        d[..., :3] *= 2
        lo, hi, k = relative_bound(h, d, (1, 1), stretch=True, aspect=True)[-3:]
        self.assertAlmostEqual(lo, 1, places=6)
        self.assertAlmostEqual(hi, 3, places=6)
        self.assertLess(k, 1.00001)

    def test_guard(self):
        from mesh_surf import plan_control_moves

        if __package__:
            from .test_pole import cage
        else:
            from test_pole import cage
        s = cage()
        for scale in (0.5, 3.0):
            m = plan_control_moves(s, {i: x * scale for i, x in s.control_points.items()})
            r = m.check_motion(allow_poles=True, keep_regions=True, max_anisotropy=1.01)
            self.assertTrue(r.clear, (scale, r))
            self.assertLess(r.anisotropy_upper, 1.01)
            self.assertEqual(max(i.anisotropy_upper for i in r.regions), r.anisotropy_upper)

    def test_inheritance(self):
        from unittest.mock import patch

        from mesh_surf import plan_control_moves
        from mesh_surf._pole_stretch import transport

        if __package__:
            from .test_drag_index import grid
        else:
            from test_drag_index import grid
        s = grid(2)
        m = plan_control_moves(s, {i: p * 2 for i, p in s.control_points.items()})
        with patch("mesh_surf._pole_stretch.transport", wraps=transport) as f:
            r = m.check_motion(min_depth=2, max_depth=2, max_anisotropy=1.01)
            self.assertEqual(f.call_count, 1)
        self.assertTrue(r.clear)
        self.assertEqual(r.boxes_checked, 21)

    def test_perturbations(self):
        from mesh_surf._affine_path import affine_path

        rng = np.random.default_rng(72)
        for _ in range(50):
            L = 0.18 * rng.normal(size=(3, 3))
            D = rng.normal(size=(3, 3))
            D *= 0.1 / np.linalg.norm(D)
            a, b, k = affine_path(L, 0.1, 1.0e-11, aspect=True)
            samples = np.eye(3) + np.linspace(0, 1, 97)[:, None, None] * (L + D)
            values = np.linalg.svd(samples, compute_uv=False)
            self.assertGreaterEqual(values[:, 2].min(), a)
            self.assertLessEqual(values[:, 0].max(), b)
            self.assertLessEqual((values[:, 0] / values[:, 2]).max(), k)

    def test_anisotropic(self):
        from mesh_surf import plan_control_moves

        if __package__:
            from .test_pole import cage
        else:
            from test_pole import cage
        s = cage()
        m = plan_control_moves(s, {i: x * [1.5, 1.4, 1.3] for i, x in s.control_points.items()})
        r = m.check_motion(allow_poles=True, max_anisotropy=1.25, max_stretch=1.51)
        self.assertTrue(r.clear, (r.stretch_upper, r.anisotropy_upper))
        self.assertGreaterEqual(r.stretch_upper, 1.4)

    def test_reversal(self):
        from mesh_surf import plan_control_moves

        if __package__:
            from .test_pole import cage
        else:
            from test_pole import cage
        s = cage()
        m = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        r = m.check_motion(allow_poles=True, max_anisotropy=1.001, keep_regions=True, max_probes=8)
        self.assertFalse(r.clear)
        self.assertTrue(np.isinf(r.anisotropy_upper))
        self.assertIsNotNone(r.witness)
