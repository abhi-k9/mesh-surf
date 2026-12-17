"""Cached selection response."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import nested
else:
    from test_drag_index import nested


class Checks(unittest.TestCase):
    def test_prepared(self):
        from unittest.mock import patch

        s = nested(3)
        field = InfluenceField(s, [2, 6])
        x = np.linspace(0.73, 0.96, 10)
        sites = field.translation_sites(4, x, 0.93)
        for d in ([0, 0.1, 0.2], [0.03, -0.02, 0.1]):
            expected = field.translation_response(4, x, 0.93, translation=d)
            with patch.object(field, "_response", side_effect=AssertionError):
                for a, b in zip(sites.response(d), expected, strict=True):
                    np.testing.assert_array_equal(a, b)
        field.plan_translation([0, 0, 0.02]).apply()
        self.assertTrue(sites.stale)
        with self.assertRaises(ValueError):
            sites.response([0, 0, 0])

    def test_batch(self):
        s = InfluenceField(nested(), [6]).translation_sites(4, [[0.91], [0.92]], [0.91, 0.95, 0.98])
        d = np.random.default_rng(17).normal(size=(2, 4, 3)) * 1.0e-3
        r = s.response(d)
        self.assertEqual(r.normal.shape, (2, 4, 2, 3, 3))
        for index in np.ndindex(2, 4):
            np.testing.assert_allclose(r.normal[index], s.response(d[index]).normal)
        with self.assertRaises(ValueError):
            s.response(np.ones((3, 2)))

    def test_offset(self):
        f = InfluenceField(nested(3), [5, 6])
        site = (5, [0.83, 0.95], 0.92)
        sites = f.translation_sites(*site)
        ds = np.eye(3) * 0.01
        expected = [f.plan_translation(d).offset(*site) for d in ds]
        np.testing.assert_allclose(sites.offset(ds), expected, atol=1e-14)

    def test_isolation(self):
        f = InfluenceField(nested(), [1])
        x = np.array([0.81, 0.85])
        p = f.translation_sites(4, x, 0.2)
        v = p.values.copy()
        g = p.gradients.copy()
        x[:] = 0.03
        p.values[:] = 0
        p.gradients[:] = 1
        np.testing.assert_array_equal(p.values, v)
        np.testing.assert_array_equal(p.gradients, g)

    def test_one_pass(self):
        from unittest.mock import patch

        f = InfluenceField(nested(), [6])
        site = (5, 0.86, 0.91)
        with patch.object(f._field, "_evaluate", wraps=f._field._evaluate) as e:
            p = f.translation_sites(*site)
        self.assertEqual(e.call_count, 1)
        self.assertAlmostEqual(p.values, f.value(*site))

    def test_linear(self):
        f = InfluenceField(nested(), [1, 6])
        site = (4, [0.88, 0.93], 0.92)
        p = f.translation_sites(*site)
        np.testing.assert_allclose(
            p.normal_change(np.eye(3)), np.moveaxis(f.normal_jacobian(*site), -1, 0)
        )

    def test_stream(self):
        f = InfluenceField(nested(), [6])
        sites = f.translation_sites(4, 0.94, 0.82)
        ds = np.eye(3) * 0.003
        stream = sites.iter_responses(iter(ds), batch_size=2)
        np.testing.assert_allclose(next(stream).normal, sites.response(ds[:2]).normal)
        f.plan_translation(ds[0]).apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            next(stream)

    def test_sides(self):
        s = nested(1)
        ids = s.insert_segment(4, "u", 0.46, continuity=0).created[::2]
        f = InfluenceField(s, ids)
        ds = np.eye(3) * 0.001
        for u, v, side in ((0.46, 0.5, "-+"), (0.46, 0.5, "++"), (1, 1, "--")):
            p = f.translation_sites(4, u, v, side=side, allow_poles=True)
            np.testing.assert_allclose(
                p.response(ds).normal,
                [f.plan_translation(d).normal(4, u, v, side=side) for d in ds],
                atol=1e-11,
            )
            self.assertEqual(p.response(np.empty((0, 3))).angle.shape, (0,))

    def test_tail(self):
        p = InfluenceField(nested(), [5]).translation_sites(4, 0.88, 0.93)
        self.assertEqual(
            [x.angle.shape for x in p.iter_responses(0.001 * np.eye(3), batch_size=2)], [(2,), (1,)]
        )
        for data, size in (([], 0), ([[1, 2]], 1), ([np.eye(3)], 2)):
            with self.assertRaises(ValueError):
                list(p.iter_responses(data, batch_size=size))
