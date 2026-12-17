"""Rational control group response on panels and connected cages."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid, nested
else:
    from test_drag_index import grid, nested


class InfluenceFieldTests(unittest.TestCase):
    def test_values(self):
        for s, site, h in [(grid(), (), 1), (nested(), (4,), 6)]:
            field = InfluenceField(s, [h, h])
            t = np.linspace(0, 1, 65)
            np.testing.assert_allclose(
                field.value(*site, t, t),
                [s.basis(*site, x, x).get(h, 0) for x in t],
                rtol=0,
                atol=1e-14,
            )
            np.testing.assert_allclose(InfluenceField(s, s.control_points).value(*site, t, t), 1)
            np.testing.assert_array_equal(InfluenceField(s, []).value(*site, t, t), 0)

    def test_partials(self):
        s = nested(3)
        field = InfluenceField(s, [1, 5, 7])
        t = np.array([0.8, 0.949, 0.993, 1.0])
        values = field.derivatives(4, t, 1)
        for i, x in enumerate(t):
            basis = s.basis_derivatives(4, x, 1)
            expected = sum(np.asarray(basis[h]) for h in (1, 5, 7) if h in basis)
            np.testing.assert_allclose(np.asarray(values)[:, i], expected, atol=1e-9)

    def test_union_cover(self):
        from mesh_surf import plan_control_moves

        for s, ids in ((grid(), [0, 1, 6]), (nested(4), [5, 6, 8])):
            field = InfluenceField(s, reversed(ids))
            m = plan_control_moves(s, {i: [0, 0, 1] for i in ids}, relative=True)
            self.assertEqual(field.windows(), m.affected_windows())

    def test_translation_identity(self):
        from mesh_surf import plan_control_moves

        s = nested(3)
        s.set_weight(6, 2.3)
        ids = (2, 6, 7)
        field = InfluenceField(s, ids)
        xyz = np.array([0.13, -0.05, 0.02])
        m = plan_control_moves(s, {h: xyz for h in ids}, relative=True)
        u, v = np.mgrid[0:1:15j, 0:1:15j]
        for f in range(7):
            np.testing.assert_allclose(
                field.value(f, u, v)[..., None] * xyz, m.offset(f, u, v), atol=1e-14
            )
        m.apply()
        self.assertTrue(field.stale)
        for method in (field.value, field.derivatives, field.windows):
            with self.assertRaisesRegex(ValueError, "stale"):
                method()

    def test_tangent_gradient(self):
        s = nested()
        field = InfluenceField(s, [2, 5])
        sites = (4, np.linspace(0.51, 0.98, 14), 0.9)
        a = s.frame(*sites)
        r = field.derivatives(*sites)
        g = field.gradient(*sites)
        for x, b in ((a.du, r.du), (a.dv, r.dv), (a.normal, 0)):
            np.testing.assert_allclose(np.sum(g * x, axis=-1), b, atol=1e-12)

    def test_normal_response(self):
        from mesh_surf import normal_jacobian

        s = nested()
        h = [2, 5]
        t = [0.88, 0.92, 0.96]
        matrices = InfluenceField(s, h).normal_jacobian(4, t, 0.97)
        for x, j in zip(t, matrices, strict=True):
            expected = normal_jacobian(s, 4, x, 0.97)
            np.testing.assert_allclose(j, sum(expected.get(i, 0) for i in h), atol=1e-11)

    def test_pole_sensitivity(self):
        from mesh_surf import normal_jacobian

        s = nested()
        h = 2
        field = InfluenceField(s, [h])
        with self.assertRaises(ValueError):
            field.gradient(4, 1, 1)
        for f in (4, 5, 6):
            matrix = field.normal_jacobian(f, 1, 1, allow_poles=True)
            expected = normal_jacobian(s, f, 1, 1, allow_poles=True)
            np.testing.assert_allclose(matrix, expected[h], atol=1e-12)

    def test_lr_sides(self):
        s = nested(1)
        ids = s.insert_segment(4, "u", 0.46, continuity=0).created[::2]
        field = InfluenceField(s, ids)
        for side in ("-+", "++"):
            table = s.basis_derivatives(4, 0.46, 0.52, side=side)
            expected = sum(np.array(table[h]) for h in ids if h in table)
            data = field.derivatives(4, 0.46, 0.52, side=side)
            np.testing.assert_allclose(data, expected, rtol=1e-10, atol=1e-10)

    def test_corner_and_crease(self):
        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        for rule in ("regular", "g2"):
            s = cube(corner_rule=rule)
            ids = [s.insert_vertex_point(0), s.set_crease(0, 1)]
            field = InfluenceField(s, ids)
            for f, u, v in ((0, 0.06, 0.08), (0, 0.4, 0), (2, 0, 0.4)):
                table = s.basis_derivatives(f, u, v)
                expected = sum(np.array(table[h]) for h in ids if h in table)
                np.testing.assert_allclose(field.derivatives(f, u, v), expected, atol=1e-10)

    def test_finite_translation(self):
        from mesh_surf import plan_control_moves

        s = nested(3)
        ids = (1, 5, 7)
        d = [0.03, -0.05, 0.02]
        move = plan_control_moves(s, {i: d for i in ids}, relative=True)
        field = InfluenceField(s, ids)
        for f in (4, 5, 6):
            sites = (f, np.array([0.62, 0.86, 0.99]), np.array([0.71, 0.92, 0.987]))
            r = field.translation_response(*sites, translation=d)
            before = s.frame(*sites)
            after = move.frame(*sites)
            area = np.cross(after.du, after.dv)
            relative = area / np.linalg.norm(np.cross(before.du, before.dv), axis=-1, keepdims=True)
            np.testing.assert_allclose(r.normal, after.normal, atol=1e-11)
            np.testing.assert_allclose(r.angle, move.normal_rotation(*sites), atol=1e-11)
            np.testing.assert_allclose(
                r.projected_area_ratio, np.sum(relative * before.normal, axis=-1), atol=1e-11
            )
            np.testing.assert_allclose(r.area_ratio, np.linalg.norm(relative, axis=-1), atol=1e-11)
            pole = field.translation_response(f, 1, 1, translation=d, allow_poles=True)
            np.testing.assert_allclose(pole.normal, move.normal(f, 1, 1), atol=1e-11)

    def test_in_plane_collapse_and_reversal(self):
        s = grid(2)
        field = InfluenceField(s, [2, 3])
        with self.assertRaisesRegex(ValueError, "singular"):
            field.translation_response(0.5, 0.5, translation=[-1, 0, 0])
        result = field.translation_response(0.5, 0.5, translation=[-2, 0, 0])
        self.assertAlmostEqual(result.projected_area_ratio, -1)
        self.assertAlmostEqual(result.angle, np.pi)
        np.testing.assert_allclose(result.normal, [0, 0, -1])

    def test_translation_inputs_and_staleness(self):
        s = grid(2)
        f = InfluenceField(s, [])
        for d in ([1, 2], [0, 0, 1j], [1, np.nan, 0]):
            with self.assertRaises(ValueError):
                f.translation_response(0, 0, translation=d)
        response = f.translation_response([], [], translation=np.zeros(3))
        self.assertEqual(response.normal.shape, (0, 3))
        s.set_control_point(0, [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "stale"):
            f.translation_response(0, 0, translation=np.zeros(3))
