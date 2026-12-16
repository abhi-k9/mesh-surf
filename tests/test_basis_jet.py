"""Rational basis reconstruction through the second native derivatives."""

import unittest
from unittest.mock import patch

import numpy as np

from mesh_surf import SplinePanel, normal_jacobian, weight_derivatives
from mesh_surf._corner import detail_coordinates

if __package__:
    from .test_spline_mesh import cube, mixed
else:
    from test_spline_mesh import cube, mixed


class BasisTests(unittest.TestCase):
    def check(self, s, site, side="++"):
        jet = s.basis_derivatives(*site, side=side)
        controls = s.control_points
        rows = np.array(list(jet.values())).T
        np.testing.assert_allclose(rows.sum(axis=1), [1, 0, 0, 0, 0, 0], atol=5e-11)
        got = rows @ np.array([controls[i] for i in jet])
        np.testing.assert_allclose(got, s.derivatives(*site, side=side), atol=5e-11)
        for i, b in s.basis(*site, side=side).items():
            self.assertAlmostEqual(b, jet[i].value)
        return jet

    def test_panel_orders_and_endpoints(self):
        rng = np.random.default_rng(13)
        for degree in ((1, 1), (2, 3), (4, 2)):
            s = SplinePanel(
                rng.normal(size=(6, 5, 3)), weights=rng.uniform(0.5, 2, (6, 5)), degree=degree
            )
            for site in ((0, 0), (0.4, 0.71), (1, 1)):
                self.check(s, site)
            self.assertTrue(any(k.value == 0 and k.du != 0 for k in self.check(s, (0, 0)).values()))

    def test_mesh_derivatives(self):
        for rule in ("cubic", "regular", "g2"):
            s = cube(corner_rule=rule)
            h = s.insert_vertex_point(0)
            s.set_weight(h, 1.6)
            s.insert_vertex_point(0)
            s.set_crease(0, 1)
            ids = s.insert_segment(0, "u", 0.47, continuity=0).created
            s.set_weight(ids[14], 1.8)
            for x, y in [(0, 0), (0.049, 0.02), (0.13, 0.07), (0.47, 0.5), (0.44, 0.32), (0.51, 0)]:
                for side in ("++", "-+"):
                    self.check(s, (0, x, y), side)
        s = mixed()
        s.insert_edge_point(1, 2)
        for f in range(7):
            self.check(s, (f, 0.93, 0.04))

    def test_normal_response(self):
        s = mixed(corner_rule="g2")
        ids = s.insert_segment(4, "u", 0.47, continuity=0).created
        site = 4, 0.47, 0.51
        jac = normal_jacobian(s, *site, side="-+")
        np.testing.assert_allclose(sum(jac.values()), 0, atol=1e-12)
        h = max(ids, key=lambda k: np.linalg.norm(jac.get(k, 0)))
        p = s.control_points[h]
        d = np.array([0.1, -0.3, 0.7])
        eps = 1e-6

        def normal(t):
            s.set_control_point(h, p + t * d)
            return s.normal(*site, side="-+")

        np.testing.assert_allclose(jac[h] @ d, (normal(eps) - normal(-eps)) / (2 * eps), atol=1e-8)
        with self.assertRaisesRegex(ValueError, "singular"):
            normal_jacobian(cube(), 0, 0, 0)

    def test_log_weight_response(self):
        for s, site in [
            (mixed(), (4, 0.47, 0.5)),
            (SplinePanel(np.eye(4)[:, :, None] * np.ones(3)), (0.5, 0.5)),
        ]:
            if len(site) == 3:
                s.insert_segment(4, "u", 0.47, continuity=1)
            jac = weight_derivatives(s, *site)
            np.testing.assert_allclose(np.sum(list(jac.values()), axis=0), 0, atol=1e-11)
            k = max(jac, key=lambda i: np.linalg.norm(jac[i].point))
            w = s.weights[k]

            def jet(t, s=s, k=k, w=w, site=site):
                s.set_weight(k, w * np.exp(t))
                return np.array(s.derivatives(*site))

            dt = 1e-5
            np.testing.assert_allclose(
                jac[k], (jet(dt) - jet(-dt)) / (2 * dt), rtol=1e-7, atol=1e-7
            )

    def test_refined_panel_knot_sides(self):
        rng = np.random.default_rng(171)
        s = SplinePanel(
            rng.normal(size=(7, 6, 3)), degree=(3, 2), weights=rng.uniform(0.7, 1.4, (7, 6))
        )
        plan = s.plan_insertion(0.42, 0.58)
        plan.apply()
        a = plan.actual
        s.edit_segment("u", a.value, a.start, a.end, continuity=0)
        for side in ("++", "-+"):
            self.check(s, (a.value, 0.58), side)

    def test_shared_mapping(self):
        s = cube(corner_rule="g2")
        s.insert_edge_point(0, 1)
        s.insert_vertex_point(0)
        s.insert_segment(0, "v", 0.52)
        with patch("mesh_surf._basis_jet.detail_coordinates", wraps=detail_coordinates) as calls:
            jet = s.basis_derivatives(0, 0.08, 0.14)
        self.assertTrue(jet)
        self.assertEqual(calls.call_count, 1)
