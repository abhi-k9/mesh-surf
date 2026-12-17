"""Reuse of motion geometry for repeated editor queries."""

import unittest
from unittest.mock import patch

from mesh_surf import MotionIndex
from mesh_surf._cell_bounds import native_cells

if __package__:
    from .test_drag_index import drag, grid
else:
    from test_drag_index import drag, grid


class DragIndexTests(unittest.TestCase):
    def test_reuse_across_plans(self):
        s = grid()
        index = MotionIndex(s)
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as extract:
            for dz in (0.01, 0.1, -0.3):
                m = drag(s, 0, dz)
                r = m.check_motion(motion_index=index)
                self.assertTrue(r.covers(m))
            self.assertEqual(sum(c.args[0] is s for c in extract.call_args_list), 1)

    def test_release(self):
        s = grid()
        c = MotionIndex(s)
        self.assertEqual(c.cell_count, 0)
        m = drag(s, 7)
        r = m.check_motion(motion_index=c)
        self.assertEqual(c.cell_count, 4)
        c.clear()
        self.assertEqual(c.cell_count, 0)
        self.assertTrue(r.covers(m))

    def test_stale(self):
        s = grid()
        c = MotionIndex(s)
        with self.assertRaises(ValueError):
            drag(grid()).check_motion(motion_index=c)
        with self.assertRaises(TypeError):
            drag(s).check_motion(motion_index=s)
        drag(s).apply()
        self.assertTrue(c.stale)
        with self.assertRaises(ValueError):
            drag(s, dz=0).check_motion(motion_index=c)
