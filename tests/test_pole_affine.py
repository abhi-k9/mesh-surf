"""Affine components of rational motion."""

import unittest

import numpy as np

from mesh_surf import plan_control_moves

if __package__:
    from .test_pole import cage
else:
    from test_pole import cage


class Checks(unittest.TestCase):
    def test_skew(self):
        from mesh_surf._pole_stretch import skew

        u, v = np.random.default_rng(81).normal(size=(2, 34, 3))
        ref = u[..., None] * v[:, None] - v[..., None] * u[:, None]
        np.testing.assert_allclose(skew(np.cross(u, v)), ref)

    def test_dilation(self):
        from mesh_surf._pole_stretch import dilation, skew

        b = skew(np.eye(3))
        t = -0.4 * b
        t[0] *= 10
        self.assertAlmostEqual(dilation(t, b), -0.4)

    def test_uniform(self):
        s = cage()
        for a in (0.5, 1.5, 3):
            m = plan_control_moves(s, {i: a * x for i, x in s.control_points.items()})
            r = m.check_motion(allow_poles=True, min_stretch=0.49, max_stretch=3.01, tighten=True)
            self.assertTrue(r.clear)
            self.assertAlmostEqual(r.stretch_lower, min(1, a), places=6)
            self.assertAlmostEqual(r.stretch_upper, max(1, a), places=6)

    def test_solve(self):
        from mesh_surf._pole_stretch import affine, skew

        rng = np.random.default_rng(37)
        b = skew(rng.normal(size=(31, 3)))
        L = rng.normal(size=(3, 3))
        for base in (b, b[:1]):
            fit = affine(L @ base, base, np.ones(len(base)), 0.1)
            np.testing.assert_allclose(fit @ base, L @ base, atol=1e-13)

    def test_affine_path(self):
        from mesh_surf._affine_path import affine_path

        m = np.diag([0.5, -0.2, 0.1])
        lo, hi = affine_path(m, 0.03, 1.0e-12)
        self.assertAlmostEqual(lo, 0.77)
        self.assertAlmostEqual(hi, 1.53)

    def test_axis_scale(self):
        s = cage()
        m = plan_control_moves(s, {i: x * [1.4, 0.95, 1.3] for i, x in s.control_points.items()})
        r = m.check_motion(
            allow_poles=True, min_stretch=0.94, max_stretch=1.41, tighten=True, max_depth=2
        )
        self.assertTrue(r.clear, (r.area_lower, r.stretch_lower, r.stretch_upper))

    def test_failure(self):
        from unittest.mock import patch

        from mesh_surf._affine_path import affine_path
        from mesh_surf._pole_stretch import affine

        x = np.eye(3)
        with patch("numpy.linalg.lstsq", side_effect=np.linalg.LinAlgError):
            self.assertIsNone(affine(x[None], x[None], np.ones(1), 0))
        with patch("numpy.linalg.eigvalsh", return_value=np.full(3, np.nan)):
            self.assertEqual(affine_path(x, 0, 1.0e-12), (0, np.inf))

    def test_nonuniform(self):
        rng = np.random.default_rng(79)
        s = cage()
        for _ in range(4):
            L = np.eye(3) + rng.normal(size=(3, 3)) * 0.08
            m = plan_control_moves(
                s, {i: L @ x + 0.001 * rng.normal(size=3) for i, x in s.control_points.items()}
            )
            r = m.check_motion(
                allow_poles=True, max_stretch=1.6, tighten=True, max_depth=1, keep_regions=True
            )
            for leaf in r.regions:
                a, b, c, d = leaf.bounds
                u, v = np.mgrid[a:b:4j, c:d:5j]
                data = m.deformation(leaf.chart, u, v, allow_poles=True)
                self.assertLessEqual(data.max_stretch.max(), leaf.stretch_upper + 1e-11)
                self.assertGreaterEqual(data.min_stretch.min(), leaf.stretch_lower - 1e-11)

    def test_units(self):
        from mesh_surf._pole_normals import relative_bound

        h = cage()._net((4, 2))[0, 0]
        for model, weight in ((1.0e90, 1.0e-60), (1.0e-95, 1.0e70), (1.0, 1.0)):
            q = h * np.array([model, model, model, 1]) * weight
            d = q.copy()
            d[..., :3] *= [0.3, -0.15, 0.2]
            a, b = relative_bound(q, d, (1, 1), stretch=True)[-2:]
            self.assertGreater(a, 0.849)
            self.assertLess(b, 1.301)
