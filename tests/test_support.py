"""Control support, motion windows and affected-only spatial checks."""

import unittest

from mesh_surf import plan_control_moves
from mesh_surf._lr import Cell
from mesh_surf._support import WindowIndex

if __package__:
    from .test_nested import nested
else:
    from test_nested import nested


class SupportTests(unittest.TestCase):
    def test_overlapping_native_roots(self):
        s = nested()
        index = WindowIndex(s, [(4, Cell(0.75, 0.9375, 0.625, 0.875))])
        for box in [Cell(0.5, 1, 0.5, 1), Cell(0.875, 1, 0.75, 1), Cell(0.8, 0.875, 0.75, 0.8125)]:
            self.assertTrue(index.touches(4, box))
            self.assertFalse(index.touches(5, box))
        self.assertFalse(index.touches(4, Cell(0.5, 0.75, 0.5, 1)))
        self.assertFalse(index.touches(4, Cell(0.875, 1, 0.875, 1)))

    def test_compact_support_of_innermost_handle(self):
        for n in (1, 2, 5, 8):
            s = nested(n)
            h = 4 + n
            m = plan_control_moves(s, {h: [0, 0, 1e-5 * 16 ** (1 - n)]}, relative=True)
            start = 1 - 4.0**-n
            self.assertEqual(
                m.affected_windows(), tuple((f, Cell(start, 1, start, 1)) for f in (4, 5, 6))
            )
            check = m.check_motion(
                allow_poles=True,
                split_profiles=True,
                max_boxes=48,
                max_angle=0.05,
                min_area_ratio=0.95,
            )
            self.assertTrue(check.clear)
            self.assertEqual(check.boxes_checked, 48)
            self.assertFalse(m.check_motion(split_profiles=True).clear)
            self.assertEqual(s.basis(4, start, 1).get(h, 0), 0)
            self.assertGreater(s.basis(4, (1 + start) / 2, 1)[h], 0)

    def test_donor_covers_all_detail_sectors(self):
        s = nested()

        def move(keys):
            return plan_control_moves(s, {k: [0, 0, 0.001] for k in keys}, relative=True)

        self.assertEqual(move([1, 6]).affected_windows(), move([1]).affected_windows())
