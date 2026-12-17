"""Per-trial and search-wide coefficient budgets."""

import unittest

if __package__:
    from .test_drag_index import drag, grid, nested
else:
    from test_drag_index import drag, grid, nested


class Checks(unittest.TestCase):
    def test_work(self):
        m = drag(grid(), 7)
        self.assertEqual(m.check_motion().coefficient_boxes, 0)
        r = m.check_motion(tighten=True)
        self.assertEqual(r.coefficient_boxes, 4)
        self.assertEqual(r.boxes_checked, 4)
        self.assertEqual(m.check_motion(max_boxes=1).coefficient_boxes, 0)

    def test_cap(self):
        from unittest.mock import patch

        from mesh_surf._motion_bounds import relative_bound

        m = drag(grid(), 7)
        for n in (0, 1, 4, 5):
            with patch("mesh_surf._motion_bounds.relative_bound", wraps=relative_bound) as call:
                r = m.check_motion(tighten=True, max_coefficient_boxes=n)
            self.assertEqual(call.call_count, min(4, n))
            self.assertEqual(r.coefficient_boxes, call.call_count)
            self.assertEqual(r.coefficient_boxes_skipped, 4 - call.call_count)
            self.assertTrue(r.clear)
        for bad in (-1, 1.5):
            with self.assertRaisesRegex(ValueError, "max_coefficient_boxes"):
                m.scaled(0).check_motion(max_coefficient_boxes=bad)

    def test_pole(self):
        from unittest.mock import patch

        m = drag(nested(2), 6, 1e-7)
        opts = {
            "allow_poles": True,
            "split_profiles": True,
            "max_stretch": 1.05,
            "min_stretch": 0.95,
        }
        r = m.check_motion(**opts)
        self.assertTrue(r.clear)
        with patch("mesh_surf._motion_bounds.corner_polynomial", side_effect=AssertionError):
            limited = m.check_motion(**opts, max_coefficient_boxes=0)
        self.assertFalse(limited.clear)
        self.assertEqual(limited.coefficient_boxes_skipped, r.coefficient_boxes)
        self.assertEqual(limited.boxes_checked, r.boxes_checked)
        self.assertEqual(m.check_motion(**opts, max_coefficient_boxes=r.coefficient_boxes), r)

    def test_adaptive(self):
        m = drag(grid(2))
        r = m.check_motion(
            min_depth=2, max_depth=2, tighten=True, max_coefficient_boxes=5, keep_regions=True
        )
        self.assertEqual(r.boxes_checked, 21)
        self.assertEqual(r.coefficient_boxes, 5)
        self.assertEqual(r.coefficient_boxes_skipped, 16)
        self.assertTrue(r.clear)
        self.assertEqual(len(r.regions), 16)

    def test_pairing(self):
        from unittest.mock import patch

        m = drag(grid(2))
        with patch("mesh_surf._motion_bounds._panel_pairs", side_effect=AssertionError):
            r = m.check_motion(max_coefficient_boxes=0, max_angle=0.001, max_probes=5)
        self.assertEqual(r.status, "violation")
        self.assertEqual(r.coefficient_boxes_skipped, 1)

    def test_totals(self):
        m = drag(grid(2))
        self.assertEqual(m.limit_motion(tighten=True).coefficient_boxes, 1)
        q = m.limit_motion(tighten=True, max_angle=0.05, steps=4)
        self.assertEqual(q.coefficient_boxes, 5)
        self.assertTrue(q.check.covers(q.move))
        self.assertGreater(q.fraction, 0)

    def test_search(self):
        m = drag(grid(2))
        for n in (0, 1, 3, 10):
            r = m.limit_motion(max_angle=0.05, steps=4, tighten=True, total_coefficient_boxes=n)
            self.assertEqual(r.coefficient_boxes, min(n, 5))
            self.assertEqual(r.trials, 5)
            self.assertTrue(r.check.clear)
        with self.assertRaisesRegex(ValueError, "total_coefficient_boxes"):
            m.limit_motion(total_coefficient_boxes=-1)

    def test_pair(self):
        if __package__:
            from .test_sweep import translate
        else:
            from test_sweep import translate
        s, t = grid(2), grid(2)
        translate(t, 2).apply()
        a, b = translate(s, 0.1), translate(t, -0.1)
        opts = {"tighten": True}
        r = a.limit_pair(
            b, first_motion_limits=opts, second_motion_limits=opts, total_coefficient_boxes=1
        )
        self.assertTrue(r.clear)
        self.assertEqual(r.fraction, 1)
        self.assertEqual(r.coefficient_boxes, 1)
        self.assertEqual(r.motion.coefficient_boxes, 1)
        self.assertEqual(r.partner_motion.coefficient_boxes_skipped, 1)
        self.assertEqual(opts, {"tighten": True})
        with self.assertRaisesRegex(ValueError, "requires motion limits"):
            a.limit_collisions(total_coefficient_boxes=1)

    def test_combined(self):
        m = drag(grid(), 7)
        limits = {"max_angle": 0.02, "tighten": True, "max_coefficient_boxes": 2}
        r = m.limit_collisions(
            affected_only=True,
            steps=6,
            motion_limits=limits,
            total_boxes=12,
            total_coefficient_boxes=3,
        )
        self.assertLessEqual(r.boxes_checked, 12)
        self.assertEqual(r.coefficient_boxes, 3)
        self.assertTrue(r.motion.clear)
        self.assertTrue(r.budget_exhausted)
        self.assertTrue(r.motion.covers(r.move))
        self.assertEqual(limits["max_coefficient_boxes"], 2)
