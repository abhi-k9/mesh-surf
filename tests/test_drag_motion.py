"""Reuse of motion geometry for repeated editor queries."""

import unittest
from unittest.mock import patch

from mesh_surf import MotionIndex
from mesh_surf._cell_bounds import native_cells

if __package__:
    from .test_drag_index import drag, grid
else:
    from test_drag_index import drag, grid


class MotionIndexTests(unittest.TestCase):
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

    def test_lr_partition(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        s = nested(1)
        h = s.insert_segment(4, "u", 0.42).created[0]
        m = drag(s, h)
        c = MotionIndex(s)
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as extract:
            a = m.check_motion(motion_index=c)
        self.assertTrue(all(x.kwargs["overlay"] is None for x in extract.call_args_list))
        self.assertEqual(a, m.check_motion())
        self.assertEqual(c.cell_count, len(m.affected_windows()))

    def test_tightening_mode(self):
        m = drag(grid(), 7)
        for p, budget in [(m, 1), (m, 100), (m.scaled(0), 1)]:
            self.assertTrue(p.check_motion(tighten=True, max_boxes=budget).tighten)
            self.assertFalse(p.check_motion(max_boxes=budget).tighten)

    def test_failed_extraction(self):
        s = grid()
        c = MotionIndex(s)
        drag(s, 0).check_motion(motion_index=c)

        def native(surface, *args, **kwargs):
            if surface is s:
                raise ValueError("failed")
            return native_cells(surface, *args, **kwargs)

        with patch("mesh_surf._motion_bounds.native_cells", side_effect=native):
            with self.assertRaises(ValueError):
                drag(s, 7).check_motion(motion_index=c)
            self.assertTrue(drag(s, 0).check_motion(motion_index=c).clear)

    def test_stricter_recheck(self):
        s = grid()
        c = MotionIndex(s)
        m = drag(s)
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as extract:
            m.check_motion(motion_index=c)
            r = m.check_motion(motion_index=c, max_angle=1e-6)
            self.assertEqual(extract.call_count, 2)
            self.assertFalse(r.clear)
            c.clear()
            m.check_motion(motion_index=c)
            self.assertEqual(extract.call_count, 4)
        self.assertEqual(m.check_motion(max_angle=1e-6), r)

    def test_search_reuse(self):
        s = grid(2)
        c = MotionIndex(s)
        m = drag(s, 0, 1)
        opts = {"max_angle": 0.2, "motion_index": c}
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as extract:
            a = m.limit_motion(**opts)
            b = m.limit_collisions(affected_only=True, motion_limits=opts)
            self.assertEqual(sum(x.args[0] is s for x in extract.call_args_list), 1)
        self.assertEqual(a.fraction, b.fraction)
        self.assertTrue(b.motion.covers(b.move))
        b.apply()
        self.assertTrue(c.stale)

    def test_replace_partition(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        s = nested(4)
        c = MotionIndex(s)
        for h in (5, 8, 6, 8):
            m = drag(s, h, 1e-7)
            opts = {"allow_poles": True, "split_profiles": True}
            self.assertEqual(m.check_motion(motion_index=c, **opts), m.check_motion(**opts))
            self.assertEqual(len(c._source), 1)

    def test_weak_trial(self):
        import gc
        from weakref import ref

        s = grid()
        c = MotionIndex(s)
        m = drag(s)
        r = ref(m)
        m.check_motion(motion_index=c)
        del m
        gc.collect()
        self.assertIsNone(r())
