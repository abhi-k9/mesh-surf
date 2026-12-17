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

    def test_quarter_turn(self):
        from mesh_surf._affine_path import _spectrum

        L = np.array([[-1, -1, 0], [1, -1, 0], [0, 0, 0]])
        t, lo, hi = _spectrum(L, 8)
        self.assertEqual(lo.min(), 0.5)
        self.assertEqual(hi.max(), 1)
        self.assertEqual(len(t), 9)

    def test_chord(self):
        from mesh_surf._affine_path import _spectrum

        L = np.diag([0.0, 0.0, -0.8])
        _, lo, hi = _spectrum(L, 1)
        self.assertLessEqual(lo[0], 0.04 + 1.0e-14)
        self.assertEqual(hi[0], 1.0)
        rng = np.random.default_rng(64)
        for _ in range(40):
            L = rng.normal(size=(3, 3))
            times, lo, hi = _spectrum(L, 4)
            for x in (0.1, 0.5, 0.73):
                f = np.eye(3) + (times[:-1] + x / 4)[:, None, None] * L
                a = np.linalg.svd(f, compute_uv=False)
                self.assertTrue((lo <= a[:, 2] ** 2 + 1.0e-12).all())
                self.assertTrue((hi >= a[:, 0] ** 2 - 1.0e-12).all())

    def test_residual(self):
        from mesh_surf._affine_path import time_bounds

        rng = np.random.default_rng(29)
        for _ in range(16):
            L = 0.6 * rng.normal(size=(3, 3))
            noise = rng.normal(size=(3, 3))
            noise *= 0.07 / np.linalg.norm(noise)
            lo, hi = time_bounds(L, 0.07, 1e-12)
            for x in (0, 0.29, 1):
                t = (np.arange(16) + x) / 16
                s = np.linalg.svd(np.eye(3) + t[:, None, None] * (L + noise), compute_uv=False)
                self.assertTrue((lo <= s[:, 2]).all() and (hi >= s[:, 0]).all())

    def test_rotation(self):
        from mesh_surf._affine_path import affine_path

        for angle in (0.5, 1.0, np.pi / 2, 2.5, np.pi):
            c, s = np.cos(angle), np.sin(angle)
            L = np.array([[c - 1, -s, 0], [s, c - 1, 0], [0, 0, 0]])
            a, b = affine_path(L, 0, 1e-12)
            self.assertAlmostEqual(a, np.cos(angle / 2), places=7)
            self.assertAlmostEqual(b, 1)

    def test_normal(self):
        from mesh_surf._pole_stretch import _complete, skew

        n = np.array([1.0, -2.0, 3.0])
        n /= np.linalg.norm(n)
        b = skew(n[None])
        for scale in (0.4, 1, 2):
            R = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) * scale
            L = (R - np.eye(3)) @ (np.eye(3) - np.outer(n, n))
            np.testing.assert_allclose(_complete(L, b), R - np.eye(3), atol=1e-14)

    def test_mixed_rotation(self):
        from mesh_surf import plan_control_moves

        if __package__:
            from .test_pole import cage
        else:
            from test_pole import cage
        s = cage()
        for angle in (0.15, 0.5, 1.0, 1.2):
            c, z = np.cos(angle), np.sin(angle)
            R = np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]])
            m = plan_control_moves(s, {i: R @ x for i, x in s.control_points.items()})
            r = m.check_motion(
                allow_poles=True,
                tighten=True,
                min_stretch=np.cos(angle / 2) - 0.001,
                max_stretch=1.001,
            )
            self.assertTrue(r.clear, (angle, r.stretch_lower, r.stretch_upper))

    def test_rotated_panel(self):
        from mesh_surf import SplinePanel, plan_control_moves

        x, y = np.mgrid[:4, :4]
        s = SplinePanel(np.stack((x, y, 0.3 * x - 0.5 * y), -1), weights=1 + 0.14 * x)
        m = plan_control_moves(s, {i: [-p[1], p[0], p[2]] for i, p in s.control_points.items()})
        r = m.check_motion(min_stretch=0.7, max_stretch=1.001, tighten=True, max_depth=1)
        self.assertTrue(r.clear, r)
        self.assertAlmostEqual(r.stretch_lower, np.sqrt(0.5), places=6)
        self.assertFalse(m.check_motion(min_stretch=0.8, max_stretch=1.001).clear)

    def test_reversal(self):
        from mesh_surf._affine_path import affine_path
        from mesh_surf._pole_stretch import _complete, skew

        for value in (-1.0, -1.01, -3.0, -123.0):
            a, b = affine_path(value * np.eye(3), 0, 1.0e-12)
            self.assertEqual(a, 0)
            self.assertGreaterEqual(b, 1.0)
        L = np.diag([-1.0, -0.5, 0])
        np.testing.assert_array_equal(_complete(L, skew(np.array([[0.0, 0.0, 1.0]]))), L)
