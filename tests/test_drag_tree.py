"""Broad-phase parity and stationary storage invariants."""

import unittest
from types import SimpleNamespace

import numpy as np

from mesh_surf._intersect import _Tree


def boxes(n):
    rng = np.random.default_rng(18)
    return [SimpleNamespace(lower=x, upper=x + 0.1) for x in rng.random((n, 3))]


class DragIndexTests(unittest.TestCase):
    def test_compact_nodes(self):
        tree = _Tree(boxes(8))
        self.assertFalse(hasattr(tree, "__dict__"))
        self.assertEqual(tree.left.size + tree.right.size, tree.size)
