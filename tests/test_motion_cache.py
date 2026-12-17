"""Bounded reuse of the last motion preview."""

import unittest

from mesh_surf import MotionIndex

if __package__:
    from .test_drag_index import drag, grid, nested
else:
    from test_drag_index import drag, grid, nested


class Checks(unittest.TestCase):
    def test_eviction(self):
        from mesh_surf._motion_coefficients import CoefficientCache

        c = CoefficientCache(2)
        c.record("x", None)
        c.record("y", (2,))
        self.assertEqual(c.find("x"), (True, None))
        c.record("z", (3,))
        self.assertEqual(c.find("y"), (False, None))
        self.assertEqual(c.find("z"), (True, (3,)))
        self.assertEqual(c.hits, 2)
        c.clear()
        self.assertEqual(c.hits, 0)
        self.assertFalse(c.results)

    def test_capacity(self):
        s = grid()
        for x in (-1, 1.4):
            with self.assertRaisesRegex(ValueError, "coefficient_capacity"):
                MotionIndex(s, coefficient_capacity=x)
        c = MotionIndex(s, coefficient_capacity=0)
        self.assertEqual((c.coefficient_hits, c.coefficient_count), (0, 0))

    def test_panel(self):
        from unittest.mock import patch

        s = grid(2)
        c = MotionIndex(s)
        m = drag(s)
        opts = {
            "motion_index": c,
            "tighten": True,
            "min_depth": 1,
            "max_depth": 1,
            "keep_regions": True,
        }
        first = m.check_motion(**opts)
        self.assertEqual(c.coefficient_count, 5)
        with (
            patch("mesh_surf._motion_bounds._subnet", side_effect=AssertionError),
            patch("mesh_surf._motion_bounds.relative_bound", side_effect=AssertionError),
        ):
            self.assertEqual(first, m.check_motion(**opts))
        self.assertEqual(c.coefficient_hits, 5)

    def test_cubic(self):
        from unittest.mock import patch

        s = nested(3)
        c = MotionIndex(s)
        m = drag(s, 7, 1e-8)
        opts = {
            "split_profiles": True,
            "allow_poles": True,
            "min_stretch": 0.95,
            "max_stretch": 1.05,
            "keep_regions": True,
        }
        first = m.check_motion(**opts)
        self.assertTrue(first.clear)
        self.assertEqual(first, m.check_motion(motion_index=c, **opts))
        with patch("mesh_surf._motion_bounds.corner_polynomial", side_effect=AssertionError):
            self.assertEqual(first, m.check_motion(motion_index=c, **opts))
        self.assertEqual(c.coefficient_hits, first.coefficient_boxes)
        self.assertGreater(c.coefficient_hits, 0)

    def test_unavailable(self):
        s = nested(3)
        m = drag(s, 7, 1e-7)
        c = MotionIndex(s)
        opts = {"allow_poles": True, "tighten": True, "motion_index": c}
        first = m.check_motion(**opts)
        self.assertFalse(first.clear)
        self.assertEqual(m.check_motion(**opts), first)
        self.assertEqual(c.coefficient_hits, first.coefficient_boxes)

    def test_stricter(self):
        s = grid(2)
        m = drag(s)
        c = MotionIndex(s)
        for limits in (
            {},
            {"max_stretch": 1.0001},
            {"max_angle": 0.001},
            {"max_anisotropy": 1.01},
            {"min_stretch": 0.9},
        ):
            opts = {"tighten": True, "keep_regions": True, **limits}
            self.assertEqual(m.check_motion(motion_index=c, **opts), m.check_motion(**opts))
        self.assertEqual(c.coefficient_count, 2)
        self.assertEqual(c.coefficient_hits, 3)

    def test_budgets(self):
        s = grid()
        c = MotionIndex(s)
        m = drag(s, 7)
        m.check_motion(motion_index=c, tighten=True)
        for n in (0, 2, 4):
            before = c.coefficient_hits
            opts = {"tighten": True, "max_coefficient_boxes": n, "keep_regions": True}
            self.assertEqual(m.check_motion(motion_index=c, **opts), m.check_motion(**opts))
            self.assertEqual(c.coefficient_hits - before, n)

    def test_invalidation(self):
        s = grid()
        c = MotionIndex(s, coefficient_capacity=2)
        for h in (7, 0, 7):
            m = drag(s, h)
            r = m.check_motion(motion_index=c, tighten=True)
            self.assertEqual(r, m.check_motion(tighten=True))
            self.assertEqual(c.coefficient_count, min(2, r.coefficient_boxes))
            self.assertEqual(c.coefficient_hits, 0)
        c.clear()
        self.assertEqual(c.coefficient_count, 0)
        m.check_motion(motion_index=c, tighten=True)
        m.apply()
        self.assertTrue(c.stale)
        with self.assertRaises(ValueError):
            drag(s).check_motion(motion_index=c, tighten=True)

    def test_pairing(self):
        from unittest.mock import patch

        s = grid()
        m = drag(s, 7)
        c = MotionIndex(s)
        r = m.check_motion(motion_index=c, tighten=True)
        with patch("mesh_surf._motion_bounds._panel_pairs", side_effect=AssertionError):
            self.assertEqual(r, m.check_motion(motion_index=c, tighten=True))

    def test_disabled(self):
        s = grid()
        m = drag(s, 7)
        c = MotionIndex(s, coefficient_capacity=0)
        for _ in range(2):
            self.assertEqual(
                m.check_motion(motion_index=c, tighten=True), m.check_motion(tighten=True)
            )
            self.assertEqual(c.coefficient_count, 0)
            self.assertEqual(c.coefficient_hits, 0)
