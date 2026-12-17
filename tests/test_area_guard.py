"""Physical area guard and witnesses."""

import unittest

import numpy as np

from mesh_surf import plan_control_moves

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    @staticmethod
    def interior():
        s = grid(2)
        return plan_control_moves(
            s, {i: x * [0.8, -0.5, 0] for i, x in s.control_points.items()}, relative=True
        )

    def test_limit(self):
        m = self.interior()
        self.assertTrue(m.check_motion(max_area_ratio=1.06).clear)
        r = m.check_motion(max_area_ratio=1.04)
        self.assertFalse(r.clear)
        self.assertEqual(len(r.issues), 1)
        self.assertTrue(r.covers(m))
        for cap in (0, 0.99, np.inf, np.nan, 1j, [1.2]):
            with self.assertRaises(ValueError):
                m.scaled(0).check_motion(max_area_ratio=cap)

    def test_polynomial(self):
        from mesh_surf._motion import _area_path

        n, a, b = _area_path(self.interior(), ([0.2, 0.5], 0.3), "++", False)
        np.testing.assert_allclose(n[:, 2], 1)
        np.testing.assert_allclose(a[:, 2], 0.3)
        np.testing.assert_allclose(b[:, 2], -0.4)

    def test_fraction(self):
        m = self.interior()
        self.assertAlmostEqual(m.area_ratio(0.2, 0.3), 0.9)
        self.assertAlmostEqual(m.area_ratio(0.2, 0.3, fraction=0.375), 1.05625)
        for t in (-1, 2, [0.5], np.nan, 1j):
            with self.assertRaises(ValueError):
                m.area_ratio(0.2, 0.3, fraction=t)
        m.apply()
        with self.assertRaises(ValueError):
            m.area_ratio(0.2, 0.3)

    def test_peak(self):
        from mesh_surf._motion import _area_path, peak_growth

        val, t = peak_growth(*_area_path(self.interior(), (0.3, 0.4), "++", False))
        self.assertAlmostEqual(val, 1.05625)
        self.assertAlmostEqual(t, 0.375)

    def test_witness(self):
        from mesh_surf import RefinementError

        m = self.interior()
        r = m.check_motion(max_area_ratio=1.04, max_probes=1)
        w = r.witness
        self.assertEqual(w.reason, "growth")
        self.assertAlmostEqual(w.value, m.area_ratio(*w.uv, side=w.side, fraction=w.fraction))
        with self.assertRaisesRegex(RefinementError, "growth"):
            m.apply(guard=r)
        self.assertFalse(m.stale)

    def test_probe_cost(self):
        from unittest.mock import patch

        from mesh_surf._motion import orientation_vectors

        with patch("mesh_surf._motion.orientation_vectors", wraps=orientation_vectors) as calls:
            self.interior().check_motion(max_area_ratio=1.04, max_probes=1)
        self.assertEqual(calls.call_count, 2)

    def test_linear(self):
        from unittest.mock import patch

        from mesh_surf import InfluenceField

        m = InfluenceField(grid(2), [2, 3]).plan_translation([1, 0, 0])
        with patch("numpy.roots", side_effect=AssertionError):
            w = m.check_motion(max_area_ratio=1.5, max_probes=1).witness
        self.assertEqual(w.fraction, 1.0)
        self.assertEqual(w.value, 2.0)

    def test_prefix(self):
        m = self.interior()
        opts = {"max_area_ratio": 1.04, "keep_regions": True}
        r = m.limit_motion(**opts)
        p = m.limit_collisions(affected_only=True, motion_limits=opts)
        self.assertGreater(r.fraction, 0.15)
        self.assertLess(r.fraction, 0.18)
        self.assertEqual(r.fraction, p.fraction)
        self.assertTrue(p.motion.covers(p.move))
        self.assertLessEqual(p.motion.area_upper, 1.04)
        p.apply()

    def test_stale_area(self):
        m = self.interior()
        r = m.check_motion(max_area_ratio=1.2)
        self.assertTrue(r.clear)
        m.apply(guard=r)
        with self.assertRaises(ValueError):
            m.area_ratio(0.5, 0.5)
