"""Revision-safe reuse in local cage and panel previews."""

import unittest

from mesh_surf import CollisionIndex, SplinePanel, plan_control_moves

if __package__:
    from .test_nested import nested
else:
    from test_nested import nested


def grid(n=6):
    return SplinePanel([[[i, j, 0] for j in range(n)] for i in range(n)], degree=1)


def drag(s, h=0, dz=0.1):
    return plan_control_moves(s, {h: [0, 0, dz]}, relative=True)


class DragIndexTests(unittest.TestCase):
    def test_snapshot_coverage(self):
        s = nested()
        self.assertFalse(CollisionIndex(s, charts=[4]).covers(s))
        self.assertTrue(CollisionIndex(s, charts=reversed(range(7))).covers(s))
        c = CollisionIndex(s)
        self.assertTrue(c.covers(s))
        self.assertFalse(c.covers(nested()))
        drag(s).apply()
        self.assertFalse(c.covers(s))
