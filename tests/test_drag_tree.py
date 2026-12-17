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

    def test_leaf_bounds(self):
        p = boxes(1)[0]
        t = _Tree([p])
        self.assertIs(t.lower, p.lower)
        self.assertIs(t.upper, p.upper)

    def test_bounds(self):
        for n in (2, 3, 7, 511):
            p = boxes(n)
            tree = _Tree(p)
            np.testing.assert_equal(tree.lower, np.min([x.lower for x in p], axis=0))
            np.testing.assert_equal(tree.upper, np.max([x.upper for x in p], axis=0))

    def test_native_order(self):
        p = boxes(63)
        ids = list(map(id, p))
        _Tree(p)
        self.assertEqual(ids, list(map(id, p)))

    def test_equal_centers(self):
        def leaves(t):
            if t.size == 1:
                yield id(t.piece)
            else:
                yield from leaves(t.left)
                yield from leaves(t.right)

        p = [SimpleNamespace(lower=np.zeros(3), upper=np.ones(3)) for _ in range(133)]
        self.assertEqual(list(leaves(_Tree(p))), list(map(id, p)))

    def test_overlap_threshold(self):
        from mesh_surf._intersect import _overlap

        for axis in range(3):
            x = np.zeros(3)
            x[axis] = 1.125
            a = SimpleNamespace(lower=np.zeros(3), upper=np.ones(3))
            b = SimpleNamespace(lower=x, upper=x + 1)
            self.assertTrue(_overlap(a, b, 0.125))
            self.assertFalse(_overlap(b, a, np.nextafter(0.125, 0)))

    def test_brute_force_pairs(self):
        from mesh_surf._intersect import _candidates

        p = boxes(137)
        tree = _Tree(p)
        got = [tuple(sorted((id(a), id(b)))) for a, b in _candidates(tree, tree, 0.015)]
        expected = [
            tuple(sorted((id(a), id(b))))
            for i, a in enumerate(p)
            for b in p[i:]
            if np.all(a.lower - b.upper <= 0.015) and np.all(b.lower - a.upper <= 0.015)
        ]
        self.assertCountEqual(got, expected)

    def test_stationary_storage(self):
        from mesh_surf._sweep import Sweep

        p = SimpleNamespace(
            cell=None, source=SimpleNamespace(chart=0), lower=np.zeros(3), upper=np.ones(3)
        )
        a = Sweep(p, p)
        self.assertIs(a.lower, p.lower)
        self.assertIs(a.upper, p.upper)

    def test_stationary_tangents(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._sweep import _generators

        a = Bounds(np.zeros(3), np.ones(3))
        g = _generators(a, a)
        self.assertTrue(np.shares_memory(a.lo, g.lo))
        self.assertEqual(g.hi.shape, (2, 3))

    def test_candidate_order(self):
        from itertools import islice

        from mesh_surf._intersect import _candidates

        p = [SimpleNamespace(lower=np.zeros(3), upper=np.ones(3), i=i) for i in range(8)]
        tree = _Tree(p)
        pairs = _candidates(tree, tree, 0.0)
        self.assertEqual(
            [(a.i, b.i) for a, b in islice(pairs, 6)],
            [(0, 0), (0, 1), (1, 1), (0, 2), (0, 3), (1, 2)],
        )
        second = _Tree(p[:2])
        self.assertEqual(len(list(_candidates(tree, second, 0.0))), 16)
