"""Physical tangent deformation."""

import unittest

import numpy as np

from mesh_surf import plan_control_moves

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid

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

    def test_principal(self):
        s = grid(2)
        m = plan_control_moves(s, {i: p * [2, 0.5, 1] for i, p in s.control_points.items()})
        a = m.deformation(0.5, 0.4)
        np.testing.assert_allclose(a.gradient, np.diag([2, 0.5, 0]))
        self.assertAlmostEqual(a.min_stretch, 0.5)
        self.assertAlmostEqual(a.max_stretch, 2.0)
        self.assertAlmostEqual(m.area_ratio(0.5, 0.4), 1)

    def test_collapse(self):
        s = grid(2)
        m = plan_control_moves(s, {i: -p for i, p in s.control_points.items()})
        for t in (0, 0.1, 0.5, 1):
            a = m.deformation(0.5, 0.5, fraction=t)
            self.assertAlmostEqual(a.max_stretch, abs(1 - 2 * t))
        with self.assertRaises(ValueError):
            m.deformation(0.5, 0.5, fraction=1.1)

    def test_rigid(self):
        s = grid(2)
        m = plan_control_moves(s, {i: [p[0], 0, p[1]] for i, p in s.control_points.items()})
        np.testing.assert_allclose(m.deformation(0.5, 0.5).green_strain, 0, atol=1.0e-14)
        np.testing.assert_allclose(
            m.deformation(0.5, 0.5, fraction=0.5).green_strain, np.diag([0, -0.25, 0])
        )

    def test_direction(self):
        s = grid(2)
        m = plan_control_moves(s, {i: p * [2, 0.5, 1] for i, p in s.control_points.items()})
        r = m.deformation(0.5, 0.5)
        np.testing.assert_allclose(r.stretch([[1, 0, 1], [0, 1e300, 0]]), [2, 0.5])
        for d in ([0, 0, 1], [0, 0, 0], [0, 0], [1j, 0, 0]):
            with self.assertRaises(ValueError):
                r.stretch(d)

    def test_batch(self):
        from mesh_surf import InfluenceField

        f = InfluenceField(grid(), [7])
        args = ([0.14, 0.21, 0.23], 0.24)
        sites = f.translation_sites(*args)
        ds = np.eye(3) * 0.12
        r = sites.deformation(ds)
        for i, d in enumerate(ds):
            expected = f.plan_translation(d).deformation(*args)
            np.testing.assert_allclose(r.gradient[i], expected.gradient, atol=1.0e-14)
        r.initial_normal[:] = 0
        np.testing.assert_allclose(sites.response(ds).area_ratio, r.min_stretch * r.max_stretch)

    def test_anisotropy(self):
        s = grid(2)
        m = plan_control_moves(
            s, {i: [2 * p[0], 0.5 * p[1], 0] for i, p in s.control_points.items()}
        )
        a = m.deformation(0.2, 0.3)
        self.assertAlmostEqual(a.area_ratio, 1)
        self.assertAlmostEqual(a.anisotropy, 4)
        m = plan_control_moves(s, {i: [0, 0, 0] for i in s.control_points})
        self.assertTrue(np.isinf(m.deformation(0.3, 0.5).anisotropy))

    def test_chunk(self):
        from unittest.mock import patch

        from mesh_surf import InfluenceField

        p = InfluenceField(grid(2), [2, 3]).translation_sites(np.linspace(0, 1, 2050), 0.4)
        with patch("numpy.linalg.svd", wraps=np.linalg.svd) as svd:
            a = p.deformation([[2, 0, 0], [0, 0, 1]])
        self.assertEqual(svd.call_count, 2)
        self.assertEqual(a.max_stretch.shape, (2, 2050))
        np.testing.assert_allclose(a.area_ratio[:, 0], [3, np.sqrt(2)])
        self.assertEqual(p.deformation(np.empty((0, 3))).max_stretch.shape, (0, 2050))

    def test_frames(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        s = nested(3)
        m = plan_control_moves(s, {2: [0.05, -0.07, 0.02], 6: [0.01, 0.01, -0.01]}, relative=True)
        for f in (4, 5, 6):
            args = (f, [0.62, 0.88, 0.93], 0.86)
            a, b = s.frame(*args), m.frame(*args)
            r = m.deformation(*args)
            for source, target in ((a.du, b.du), (a.dv, b.dv), (a.normal, 0)):
                np.testing.assert_allclose(
                    np.einsum("...ij,...j->...i", r.gradient, source), target, atol=1.0e-12
                )
            self.assertAlmostEqual(
                m.deformation(f, 1, 1, allow_poles=True).area_ratio,
                m.area_ratio(f, 1, 1, allow_poles=True),
            )
        m.apply()
        with self.assertRaises(ValueError):
            m.deformation(4, 0.2, 0.3)

    def test_shear(self):
        s = grid(2)
        m = plan_control_moves(s, {i: [p[0] + p[1], p[1], 0] for i, p in s.control_points.items()})
        a = m.deformation(0.7, 0.3)
        self.assertAlmostEqual(a.area_ratio, 1)
        self.assertAlmostEqual(a.max_stretch, (1 + np.sqrt(5)) / 2)
