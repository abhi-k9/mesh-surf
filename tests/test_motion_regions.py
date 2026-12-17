"""Local control translation bounds."""

import unittest

import numpy as np

from mesh_surf import InfluenceField, plan_control_moves

if __package__:
    from .test_drag_index import grid, nested
else:
    from test_drag_index import grid, nested


class Checks(unittest.TestCase):
    def test_plan(self):
        for s in (grid(), nested(2)):
            f = InfluenceField(s, iter([1, 2, 1]))
            d = np.array([0.01, -0.02, 0.03])
            m = f.plan_translation(d)
            self.assertEqual(m.motions, plan_control_moves(s, {1: d, 2: d}, relative=True).motions)
            self.assertEqual(f.controls, (1, 2))
            self.assertEqual(m.affected_windows(), f.windows())
            with self.assertRaises(ValueError):
                f.plan_translation([1, 0, 1j])
            m.apply()
            with self.assertRaisesRegex(ValueError, "stale"):
                f.plan_translation(d)

    def test_empty(self):
        f = InfluenceField(grid(), [])
        with self.assertRaises(AttributeError):
            f.controls = (1,)
        with self.assertRaisesRegex(ValueError, "empty"):
            f.plan_translation([0, 0, 0])

    def test_cover(self):
        m = InfluenceField(grid(), [7]).plan_translation([0, 0, 0.01])
        self.assertIsNone(m.check_motion().regions)
        r = m.check_motion(keep_regions=True)
        self.assertTrue(r.clear)
        self.assertEqual(len(r.regions), 4)
        self.assertEqual(r.area_lower, min(x.area_lower for x in r.regions))
        self.assertEqual(r.angle_upper, max(x.angle_upper for x in r.regions))
        with self.assertRaises(TypeError):
            m.check_motion(keep_regions=1)

    def test_uncovered(self):
        m = InfluenceField(grid(), [7]).plan_translation([0, 0, 0.1])
        r = m.check_motion(max_boxes=1, keep_regions=True)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.regions, r.issues)
        self.assertEqual(len(r.regions), len(m.affected_windows()))
        self.assertTrue(all(np.isneginf(x.area_lower) for x in r.regions))
        self.assertEqual(m.scaled(0).check_motion(keep_regions=True).regions, ())

    def test_knot(self):
        m = InfluenceField(grid(), [7]).plan_translation([0, 0, 0.1])
        r = m.check_motion(keep_regions=True)
        self.assertEqual(len(r.regions_at(0.2, 0.2)), 4)
        self.assertEqual(r.regions_at(1, 1), ())
        with self.assertRaises(ValueError):
            r.regions_at(-0.1, 0.2)
        with self.assertRaises(ValueError):
            m.check_motion().regions_at(0.2, 0.2)

    def test_native_domain(self):
        from mesh_surf import SplinePanel

        s = SplinePanel(
            [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]],
            degree=1,
            knots=([-3, -3, -2, -2], [4, 4, 7, 7]),
        )
        m = InfluenceField(s, [0]).plan_translation([0, 0, 0.1])
        r = m.check_motion(keep_regions=True)
        self.assertEqual(r.regions_at(-2.5, 5), r.regions)
        with self.assertRaises(ValueError):
            r.regions_at(0, 0)

    def test_chart(self):
        r = (
            InfluenceField(nested(), [6])
            .plan_translation([0, 0, 0.001])
            .check_motion(keep_regions=True)
        )
        self.assertTrue(r.regions_at(4, 1, 1))
        self.assertEqual(r.regions_at(0, 1, 1), ())
        for site in ((0, 0), (7, 0, 0), (0, np.nan, 0)):
            with self.assertRaises(ValueError):
                r.regions_at(*site)

    def test_resolution(self):
        m = InfluenceField(grid(2), [0]).plan_translation([0, 0, 0.01])
        r = m.check_motion(keep_regions=True, min_depth=2, max_depth=2)
        self.assertEqual(len(r.regions), 16)
        self.assertEqual(r.boxes_checked, 21)
        self.assertTrue(r.clear)
        self.assertLessEqual(r.angle_upper, m.check_motion().angle_upper)
        with self.assertRaises(ValueError):
            m.check_motion(min_depth=1)

    def test_partial(self):
        m = InfluenceField(grid(2), [0]).plan_translation([0, 0, 1])
        r = m.check_motion(keep_regions=True, min_depth=2, max_depth=2, max_boxes=9, max_angle=0.9)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(len(r.regions), 7)
        self.assertEqual(
            sum((b - a) * (d - c) for a, b, c, d in (x.bounds for x in r.regions)), 1.0
        )
        self.assertTrue(set(r.issues) <= set(r.regions))

    def test_applied(self):
        m = InfluenceField(grid(2), [0]).plan_translation([0, 0, 0.01])
        r = m.check_motion(keep_regions=True)
        m.apply(guard=r)
        self.assertFalse(r.covers(m))
        self.assertEqual(r.regions_at(0.5, 0.5), r.regions)
