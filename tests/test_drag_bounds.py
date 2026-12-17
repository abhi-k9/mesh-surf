"""Bounds for partial redraws during a control drag."""

import unittest

if __package__:
    from .test_drag_index import drag, grid, nested
else:
    from test_drag_index import drag, grid, nested


class DragIndexTests(unittest.TestCase):
    def test_local_sweep(self):
        for s, i, n in ((grid(), 0, 1), (nested(4), 8, 3)):
            m = drag(s, i)
            boxes = m.swept_bounds(affected_only=True)
            self.assertEqual(len(boxes), n)
            self.assertTrue(set(boxes) <= set(m.swept_bounds()))
            self.assertEqual(m.scaled(0).swept_bounds(affected_only=True), ())

    def test_subdivide_sweep(self):
        m = drag(grid())
        boxes = m.swept_bounds(affected_only=True, depth=2)
        self.assertEqual(len(boxes), 16)
        with self.assertRaises(ValueError):
            m.swept_bounds(depth=-1)

    def test_cached_redraw(self):
        from mesh_surf import CollisionIndex

        for s, h in ((grid(), 7), (nested(3), 7)):
            m = drag(s, h)
            plain = m.swept_bounds(affected_only=True, depth=1)
            cached = m.swept_bounds(affected_only=True, depth=1, self_index=CollisionIndex(s))
            self.assertCountEqual(plain, cached)

    def test_time_range(self):
        from mesh_surf._sweep import time_range

        for bad in ((1, 0), (0, 1.1), (-1, 0), [0], [0, 1j], [0, float("nan")]):
            with self.assertRaises(ValueError):
                time_range(bad)
        self.assertEqual(time_range((0.5, 0.5)), (0.5, 0.5))

    def test_partial_sweep(self):
        from mesh_surf import plan_control_moves

        s = grid(2)
        m = plan_control_moves(s, {i: [0, 0, 4] for i in s.control_points}, relative=True)
        (b,) = m.swept_bounds(interval=(0.25, 0.625))
        self.assertAlmostEqual(b.lower[2], 1)
        self.assertAlmostEqual(b.upper[2], 2.5)

    def test_partial_contains_samples(self):
        import numpy as np

        s = nested(3)
        m = drag(s, 7, -0.1)
        opts = {"affected_only": True, "depth": 1}
        for orig, b in zip(
            m.swept_bounds(**opts), m.swept_bounds(interval=(0.1, 0.6), **opts), strict=True
        ):
            self.assertTrue(np.all(np.array(orig.lower) <= b.lower))
            self.assertTrue(np.all(np.array(orig.upper) >= b.upper))
            a, c, d, e = b.bounds
            args = (b.chart, (a + c) / 2, (d + e) / 2)
            for t in [0.1, 0.35, 0.6]:
                p = s.point(*args) + t * m.offset_at(*args)
                self.assertTrue(np.all(p >= b.lower) and np.all(p <= b.upper))

    def test_box_cap(self):
        from mesh_surf import RefinementError

        m = drag(grid(2))
        with self.assertRaisesRegex(RefinementError, "max_boxes"):
            m.swept_bounds(depth=18, max_boxes=3)
        self.assertEqual(len(m.swept_bounds(depth=1, max_boxes=4)), 4)
        self.assertEqual(m.scaled(0).swept_bounds(max_boxes=0, affected_only=True), ())

    def test_snapshot_boxes(self):
        from mesh_surf import CollisionIndex

        s = nested()
        c = CollisionIndex(s, charts=[6, 4])
        boxes = c.bounds()
        self.assertEqual(len(boxes), c.cell_count)
        self.assertEqual(list(dict.fromkeys(b.chart for b in boxes)), [6, 4])
        drag(s).apply()
        with self.assertRaises(ValueError):
            c.bounds()

    def test_affected_charts(self):
        m = drag(nested(), 6)
        self.assertEqual(m.affected_charts(), (4, 5, 6))
        self.assertEqual(m.scaled(0).affected_charts(), ())
        self.assertIsNone(drag(grid()).affected_charts())
        m.apply()
        with self.assertRaises(ValueError):
            m.affected_charts()

    def test_instant_sweep(self):
        from mesh_surf import plan_control_moves

        s = grid(2)
        m = plan_control_moves(s, {i: [0, 0, -4] for i in s.control_points}, relative=True)
        (b,) = m.swept_bounds(interval=(0.75, 0.75))
        self.assertAlmostEqual(b.lower[2], -3)
        self.assertAlmostEqual(b.upper[2], -3)
