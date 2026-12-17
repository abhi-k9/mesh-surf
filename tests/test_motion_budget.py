"""Per-trial and search-wide coefficient budgets."""

import unittest

if __package__:
    from .test_drag_index import drag, grid
else:
    from test_drag_index import drag, grid


class Checks(unittest.TestCase):
    def test_work(self):
        m = drag(grid(), 7)
        self.assertEqual(m.check_motion().coefficient_boxes, 0)
        r = m.check_motion(tighten=True)
        self.assertEqual(r.coefficient_boxes, 4)
        self.assertEqual(r.boxes_checked, 4)
        self.assertEqual(m.check_motion(max_boxes=1).coefficient_boxes, 0)
