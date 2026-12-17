"""Spatial candidate filters for CAD selection."""

import unittest

import numpy as np

from mesh_surf import CollisionIndex

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class SelectionTests(unittest.TestCase):
    def test_box(self):
        c = CollisionIndex(grid())
        a, b = np.array([1, 2, 0]), np.array([2, 3, 0])
        expected = [p for p in c.bounds() if np.all(p.lower <= b) and np.all(p.upper >= a)]
        self.assertEqual(len(expected), 9)
        self.assertCountEqual(c.box_candidates(a, b), expected)

    def test_box_tolerance(self):
        c = CollisionIndex(grid())
        x = [0.5, 0.5, 0.5]
        self.assertEqual(c.box_candidates(x, x), ())
        self.assertEqual(len(c.box_candidates(x, x, tolerance=0.5)), 4)
        with self.assertRaises(ValueError):
            c.box_candidates(x, x, tolerance=-1)

    def test_sphere(self):
        c = CollisionIndex(grid())
        self.assertEqual(len(c.sphere_candidates([0.5, 0.5, 0], 0.5)), 3)
        self.assertEqual(len(c.sphere_candidates([1, 1, 0], 0)), 4)

    def test_plane_scaling(self):
        c = CollisionIndex(grid())
        for k in (1, -1, 1e-180, 1e180):
            self.assertEqual(len(c.plane_candidates([k, 0, 0], -1.5 * k)), 5)
            self.assertEqual(len(c.plane_candidates([k, 0, 0], -1.5 * k, tolerance=0.5)), 15)
        with self.assertRaises(ValueError):
            c.plane_candidates([0, 0, 0], 2)

    def test_segment(self):
        c = CollisionIndex(grid())
        self.assertEqual(len(c.segment_candidates([2.5, 2.5, -1], [2.5, 2.5, 1])), 1)
        self.assertFalse(c.segment_candidates([2.5, 2.5, -1], [2.5, 2.5, -0.1]))
        self.assertEqual(len(c.segment_candidates([1, 1, 0], [1, 1, 0])), 4)

    def test_query_cap(self):
        from mesh_surf import RefinementError

        c = CollisionIndex(grid())
        self.assertFalse(c.sphere_candidates([0, 0, 10], 1, max_candidates=0))
        with self.assertRaises(RefinementError):
            c.plane_candidates([0, 0, 1], 0, max_candidates=2)

    def test_leaf_parity(self):
        c = CollisionIndex(grid())
        self.assertCountEqual(c.plane_candidates([0, 0, 1], 0), c.bounds())

    def test_large_world(self):
        from mesh_surf import SplinePanel

        x = 2.0**46
        s = SplinePanel([[[x + i, j, 2] for j in range(3)] for i in range(3)], degree=1)
        c = CollisionIndex(s)
        p = [x + 1, 1, 2]
        self.assertEqual(len(c.box_candidates(p, p)), 4)
        self.assertEqual(len(c.segment_candidates(p, p)), 4)
        self.assertEqual(len(c.plane_candidates([0, 0, 1], -2)), 4)
        self.assertFalse(c.sphere_candidates([x + 1, 1, 3], 0.9))

    def test_selection_and_staleness(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        s = nested()
        c = CollisionIndex(s, charts=[4])
        a = [1, 1, 1]
        self.assertEqual({b.chart for b in c.sphere_candidates(a, 10)}, {4})
        with self.assertRaises(ValueError):
            c.box_candidates(a, [0, 0, 0])
        for p in ([1, 2], [1, 2, np.inf], [1, 2, 1j]):
            with self.assertRaises(ValueError):
                c.sphere_candidates(p, 1)
        s.insert_face_point(1)
        for method, args in (
            (c.box_candidates, (a, a)),
            (c.segment_candidates, (a, a)),
            (c.sphere_candidates, (a, 1)),
            (c.plane_candidates, (a, 0)),
        ):
            with self.assertRaisesRegex(ValueError, "stale"):
                method(*args)
