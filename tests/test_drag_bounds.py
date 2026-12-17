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
