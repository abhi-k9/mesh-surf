"""Directions on tiny cubic corner paths."""

import unittest

import numpy as np

if __package__:
    from .test_g2 import cube
else:
    from test_g2 import cube


class Checks(unittest.TestCase):
    def test_fractions(self):
        from mesh_surf._pole_frames import _fractions

        a, b = _fractions(
            np.array([1.0e-300, 0, 1.0e-300, 1.0e-300]),
            np.array([1.0e-150, 1.0e-300, 0.0, 2.0e-150]),
        )
        np.testing.assert_allclose(a, [0.5, 0, 1, 0.2])
        np.testing.assert_allclose(a + b, 1)

    def test_partial(self):
        from mesh_surf._bezier import bernstein, tensor_field
        from mesh_surf._pole_frames import _partial

        rng = np.random.default_rng(58)
        net = rng.normal(size=(3, 4, 4))
        net[0, :2] = 0
        x, y = rng.random((2, 24))
        expected = tensor_field(bernstein(x, 2), bernstein(y, 3), net) / (x + y * y)[:, None]
        np.testing.assert_allclose(_partial(net, x, y), expected, atol=1.0e-14)

    def test_detail(self):
        from mesh_surf._pole_frames import _core

        s = cube("cubic")
        for _ in range(3):
            s.insert_vertex_point(0)
        key = (0, 0)
        x = np.array([1.0e-300, 0.3])
        ok = _core(s._in_cell[key], key, (0, 0), x, x)
        np.testing.assert_array_equal(ok, [True, False])

    def test_mixed_extremes(self):
        s = cube("cubic")
        tiny = np.nextafter(0.0, 1.0)
        x = np.array([tiny, 0, 1.0e-160, tiny, 0.1])
        y = np.array([0, tiny, tiny, tiny, 0.3])
        frame = s.frame(0, x, y)
        jet = s.derivatives(0, x, y)
        np.testing.assert_array_equal(frame.du, jet.du)
        np.testing.assert_array_equal(frame.dv, jet.dv)
        np.testing.assert_allclose(
            frame.normal[:4], np.repeat(s.normal(0, 0, 0)[None], 4, axis=0), atol=1e-13
        )

    def test_deformation(self):
        from mesh_surf import InfluenceField

        s = cube("cubic")
        m = InfluenceField(s, [0]).plan_translation([0.01, 0.005, 0])
        a = m.deformation(0, [0, 1e-300], [1e-300, 0], allow_poles=True)
        b = m.deformation(0, [0, 1e-12], [1e-12, 0])
        np.testing.assert_allclose(a.gradient, b.gradient, atol=1e-12)
        np.testing.assert_allclose(
            a.area_ratio, m.area_ratio(0, [0, 1e-300], [1e-300, 0], allow_poles=True)
        )

    def test_strict(self):
        from mesh_surf import InfluenceField

        s = cube("cubic")
        m = InfluenceField(s, [0]).plan_translation([0.01, 0.005, 0])
        for u, v in ((0, 1e-300), (1e-300, 0)):
            a = m.deformation(0, u, v)
            np.testing.assert_allclose(
                a.gradient, m.deformation(0, u, v, allow_poles=True).gradient
            )
        with self.assertRaises(ValueError):
            m.deformation(0, 0, 0)

    def test_selection(self):
        from unittest.mock import patch

        from mesh_surf import InfluenceField

        f = InfluenceField(cube("cubic"), [0])
        for allow, x in ((False, 1e-300), (True, 0)):
            with patch.object(f._field, "_evaluate", wraps=f._field._evaluate) as evaluate:
                p = f.translation_sites(0, x, 0, allow_poles=allow)
            self.assertEqual(evaluate.call_count, 1)
            np.testing.assert_allclose(p.gradients, f.gradient(0, x, 0, allow_poles=allow))
            self.assertAlmostEqual(p.values, f.value(0, x, 0))

    def test_subnormal(self):
        s = cube("cubic")
        tiny = np.nextafter(0.0, 1.0)
        with np.errstate(under="raise"):
            n = s.normal(0, [tiny, 0], [0, tiny])
            self.assertEqual(np.geterr()["under"], "raise")
        np.testing.assert_allclose(n, [s.normal(0, 0, 0)] * 2, atol=1e-13)

    def test_nested(self):
        from mesh_surf import InfluenceField

        s = cube("cubic")
        for _ in range(3):
            h = s.insert_vertex_point(0)
        x = np.array([0, 1e-300, 1e-200])
        y = np.array([1e-300, 0, 1e-200])
        for key in (0, h):
            m = InfluenceField(s, [key]).plan_translation([0.01, -0.005, 0.002])
            a = m.deformation(0, x, y)
            b = m.deformation(0, np.where(x > 0, 1e-12, x), np.where(y > 0, 1e-12, y))
            np.testing.assert_allclose(a.gradient, b.gradient, atol=2e-12)

    def test_sensitivity(self):
        from mesh_surf import InfluenceField, normal_jacobian, normal_weight_derivatives

        s = cube("cubic")
        tiny = np.nextafter(0.0, 1.0)
        for level in range(3):
            if level:
                h = s.insert_vertex_point(0)
                s.set_weight(h, 1.3)
            for x, y in ((1e-300, 0), (0, tiny), (tiny, tiny), (1e-300, 1e-150)):
                site = (0, x, y)
                with np.errstate(under="raise"):
                    jac = normal_jacobian(s, *site)
                    log = normal_weight_derivatives(s, *site)
                np.testing.assert_allclose(sum(jac.values()), 0, atol=1e-12)
                np.testing.assert_allclose(sum(log.values()), 0, atol=1e-12)
                for i, J in jac.items():
                    expected = InfluenceField(s, [i]).normal_jacobian(*site)
                    np.testing.assert_allclose(J, expected, atol=1e-12)
                    np.testing.assert_allclose(
                        log[i], J @ (s.control_points[i] - s.point(*site)), atol=1e-12
                    )
        with self.assertRaises(ValueError):
            normal_jacobian(s, 0, 0, 0)
        self.assertTrue(normal_weight_derivatives(s, 0, 0, 0, allow_poles=True))
