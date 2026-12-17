"""Analytic control group paths."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    @staticmethod
    def plane():
        return InfluenceField(grid(2), [2, 3]).translation_sites(0.3, 0.5)

    def test_rates(self):
        sites = self.plane()
        ds = np.array([[0.2, 1, -1], [-1, 0, 0.1]])
        p, q = sites._rates(ds)
        np.testing.assert_allclose(p, ds[:, 0])
        np.testing.assert_allclose(q, abs(ds[:, 2]))
        np.testing.assert_allclose(np.hypot(1 + p, q), sites.response(ds).area_ratio)

    def test_interior(self):
        r = self.plane().extrema([-2, 0, 1])
        self.assertAlmostEqual(r.min_area_fraction, 0.4)
        self.assertAlmostEqual(r.min_area_ratio, 1 / np.sqrt(5))
        self.assertAlmostEqual(r.max_area_ratio, np.sqrt(2))
        self.assertAlmostEqual(r.min_projected_area_ratio, -1)

    def test_small(self):
        sites = self.plane()
        ds = [[-7, 0, 1e-22], [-3, 0, 0], [0, 1, 0], [1, 0, 1]]
        r = sites.extrema(ds)
        np.testing.assert_allclose(r.min_area_ratio, [1e-22 / 7, 0, 1, 1], atol=0, rtol=1.0e-13)
        np.testing.assert_allclose(r.min_area_fraction, [1 / 7, 1 / 3, 0, 0])

    def test_angle(self):
        p = self.plane()
        self.assertEqual(p.extrema([-2, 0, 0]).max_angle, np.inf)
        d = [-2, 0, 1]
        r = p.extrema(d)
        self.assertAlmostEqual(r.max_angle, 3 * np.pi / 4)
        self.assertLessEqual(
            p.response(np.linspace(0, 1, 100)[:, None] * d).angle.max(), r.max_angle
        )

    def test_area_derivative(self):
        p = self.plane()
        d = np.array([-0.4, 0.7, 0.8])
        np.testing.assert_allclose(p.area_gradient(d), [0.6, 0, 0.8])
        self.assertEqual(p.area_gradient([d, d]).shape, (2, 3))
        with self.assertRaises(ValueError):
            p.area_gradient([-1, 0, 0])

    def test_normal_derivative(self):
        f = InfluenceField(grid(), [7])
        site = ([0.13, 0.22], 0.25)
        p = f.translation_sites(*site)
        J = p.normal_jacobian(np.zeros(3))
        np.testing.assert_allclose(J, f.normal_jacobian(*site), atol=1e-15)
        d = np.array([0.05, 0.02, 0.1])
        np.testing.assert_allclose(
            np.einsum("...i,...ij->...j", p.response(d).normal, p.normal_jacobian(d)), 0, atol=1e-14
        )

    def test_hessian(self):
        p = self.plane()
        d = np.array([-0.4, 0.7, 0.8])
        tangent = [-0.8, 0, 0.6]
        np.testing.assert_allclose(p.area_hessian(d), np.outer(tangent, tangent))
        np.testing.assert_allclose(p.area_hessian([d, d]).shape, (2, 3, 3))

    def test_skew(self):
        p = self.plane()
        j = p.area_vector_jacobian
        np.testing.assert_array_equal(j, -j.T)
        d = np.array([0.1, 0.4, 0.23])
        r = p.response(d)
        np.testing.assert_allclose(j @ d + [0, 0, 1], r.normal * r.area_ratio)

    def test_mixed(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        p = InfluenceField(nested(), [2, 6]).translation_sites(
            4, [0.85, 0.95, 1], [0.9, 0.92, 1], allow_poles=True
        )
        d = np.array([0.001, -0.002, 0.003])
        eps = 1.0e-6
        for step in np.eye(3):
            a, b = d + eps * step, d - eps * step
            ra, rb = p.response(a), p.response(b)
            for j, x, y in [
                (p.area_gradient(d), ra.area_ratio, rb.area_ratio),
                (p.normal_jacobian(d), ra.normal, rb.normal),
                (p.area_hessian(d), p.area_gradient(a), p.area_gradient(b)),
            ]:
                np.testing.assert_allclose(j @ step, (x - y) / (2 * eps), rtol=1.0e-6, atol=1.0e-7)

    def test_edge(self):
        p = self.plane()
        with self.assertRaises(ValueError):
            p.extrema([np.inf, 0, 0])
        self.assertEqual(p.extrema(np.empty((0, 3))).min_area_ratio.shape, (0,))
