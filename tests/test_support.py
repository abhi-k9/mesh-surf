"""Control support, motion windows and affected-only spatial checks."""

import unittest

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
