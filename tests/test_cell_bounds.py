"""Algebraic tests for batched Bernstein restriction on clipped cell boxes."""

import unittest
from math import comb

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import SplineMesh, SplinePanel
from mesh_surf._cell_bounds import _hits, _transforms, native_cells, overlaps
from mesh_surf._mesh_bounds import _restriction
from mesh_surf._seam_bounds import _directional
from mesh_surf._tessellation_bounds import TessellationBounds


def basis(p, x):
    return np.stack([comb(p, i) * x**i * (1 - x) ** (p - i) for i in range(p + 1)], axis=-1)


class RestrictionTests(unittest.TestCase):
    def test_restriction_reproduces_bernstein_basis_on_each_interval(self):
        # Check evaluation, not just agreement with the two-split algorithm.
        rng = np.random.default_rng(512)
        spans = np.sort(rng.uniform(size=(1024, 2)), axis=1)
        spans[:6] = [
            [0, 1],
            [0, 0.25],
            [0.75, 1],
            [0.5, 0.5],
            [0, np.finfo(float).tiny],
            [np.nextafter(1, 0), 1],
        ]
        t = np.array([0.0, 0.125, 0.5, 0.9, 1.0])
        sizes = {1, 2, 3, 4, 5, 6, 8, 13}
        for n in (1, 8, 9, 1024):
            a, b = spans[:n].T
            matrices = _transforms(sizes, spans[:n])
            self.assertEqual(matrices.keys(), sizes)
            x = (1 - t) * a[:, None] + t * b[:, None]
            for m, matrix in matrices.items():
                with self.subTest(n=n, size=m):
                    self.assertEqual(matrix.shape, (n, m, m))
                    self.assertTrue((matrix >= 0).all())
                    assert_allclose(matrix.sum(axis=2), 1, atol=3e-15, rtol=0)
                    assert_array_equal(matrix[0], np.eye(m))
                    assert_allclose(basis(m - 1, t) @ matrix, basis(m - 1, x), atol=4e-15, rtol=0)

    def test_partial_degree_sets_and_noncontiguous_spans(self):
        rng = np.random.default_rng(12)
        data = np.sort(rng.uniform(size=(65, 2, 2)), axis=2)
        # Real clipped rectangles interleave u and v. Repeated spans can
        # straddle the last short batch.
        data[-1] = data[0]
        copy = data.copy()
        for spans in (data[:, 0], data[::-1, 1]):
            for sizes in ({1}, {3, 4, 5}, {1, 6}, {7, 8, 9}):
                matrices = _transforms(sizes, spans)
                self.assertEqual(matrices.keys(), sizes)
                for size, matrix in matrices.items():
                    expected = np.stack([_restriction(size - 1, a, b) for a, b in spans])
                    assert_allclose(matrix, expected, atol=3e-15, rtol=0)
        assert_array_equal(data, copy)


class OverlapTests(unittest.TestCase):
    def test_weighted_tangent_intervals(self):
        rng = np.random.default_rng(38)
        w = rng.uniform(0.6, 2.4, (4, 4))
        s = SplinePanel(rng.normal(size=(4, 4, 3)), weights=w)
        cells = native_cells(s, None, s._origin)[-1]
        lo, hi = np.array([[0.25, 0.4]]), np.array([[0.62, 0.65]])
        ((_, _, _, fields),) = overlaps(cells, lo, hi, weighted=True)
        self.assertEqual(len(fields), 3)
        uv = rng.uniform(lo, hi, size=(64, 2))
        denom = np.einsum("ni,ij,nj->n", basis(3, uv[:, 0]), w, basis(3, uv[:, 1]))
        frame = s.frame(*uv.T)
        for enclosure, t in zip(fields[1:], (frame.du, frame.dv)):
            self.assertTrue(np.all(enclosure.lo <= t * denom[:, None] + 1e-13))
            self.assertTrue(np.all(enclosure.hi >= t * denom[:, None] - 1e-13))

    def test_many_cells_and_both_sides_of_constant_knots(self):
        roots = np.array([[i, i + 1, 0, 1] for i in range(257)])
        low = np.array([[0.0, 0.0]] * 9 + [[128.0, 0.0], [257.0, 1.0], [15.0, 0.0]])
        high = np.array([[257.0, 1.0]] * 9 + [[128.0, 1.0], [257.0, 1.0], [16.0, 1.0]])
        seen = []
        for cells, rows in _hits(roots, low, high):
            self.assertLessEqual(len(rows), 1024)
            seen.extend(zip(rows, cells, strict=True))
        expected = [(r, i) for r in range(9) for i in range(257)]
        self.assertCountEqual(seen, expected + [(9, 127), (9, 128), (10, 256), (11, 15)])

    def test_panel_groups_preserve_cell_scale_and_crossing_slopes(self):
        n = 131
        x = np.arange(n, dtype=float)
        x[-1] = 2.0**34
        s = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in x], degree=1)
        bounds = TessellationBounds(s, np.array([-1]))
        groups = bounds.cells[-1]
        self.assertEqual([len(roots) for roots, _, _ in groups], [128, 2])
        self.assertFalse(bounds.exhausted(0.0, 1e-10))
        uv = np.array(
            [
                [[0.0, 0.0], [0.5 / (n - 1), 0.0], [0.0, 0.75]],
                [[1.0 - 0.5 / (n - 1), 0.0], [1.0, 0.0], [1.0, 0.75]],
            ]
        )
        xyz = s.point(*uv.transpose(2, 0, 1))
        upper = bounds.enclose(-1, uv, xyz, np.zeros((2, 4)), None)
        self.assertLess(upper[0], 1e-10)
        self.assertGreater(upper[1], 1e-4)
        trace = _directional(groups, np.array([[[0.0, 0.5], [1.0, 0.5]]]))
        self.assertGreater(trace.width[0, 0], 1e12)
        self.assertTrue(np.isinf(trace.bend.hi).all())

    def test_panel_knot_includes_both_sides_with_unequal_weights(self):
        s = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 1), (1, 0))],
            degree=1,
            weights=[[1, 1], [3, 3], [2, 2]],
        )
        groups = native_cells(s, None, s._origin)[-1]
        batches = list(overlaps(groups, np.array([[0.5, 0.2]]), np.array([[0.5, 0.8]])))
        self.assertEqual(len(batches), 1)
        rows, _, inside, fields = batches[0]
        assert_array_equal(rows, [0, 0])
        self.assertTrue(inside.all())
        self.assertGreater(fields[1].lo[0, 2], 0)
        self.assertLess(fields[1].hi[1, 2], 0)

    def test_grouped_intervals_match_independent_cells_with_edits(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.5)],
            [(0, 1, 2, 3), (1, 4, 2)],
            corner_rule="g2",
        )
        crease = s.set_crease(1, 2)
        s.set_weight(crease, 1.25)
        handles = s.insert_segment(2, "u", 0.39).created
        h = max(handles, key=lambda i: s.basis(2, 0.625, 0.5).get(i, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.7])
        s.set_weight(h, 1.125)
        groups = native_cells(s, [2], s._origin)[2]
        self.assertTrue(any(len(c) > 1 and src.details for c, _, src in groups))
        separate = [
            (boxes[i : i + 1], {k: v[i : i + 1] for k, v in nets.items()}, src)
            for boxes, nets, src in groups
            for i in range(len(boxes))
        ]
        rng = np.random.default_rng(94)
        path = rng.random((49, 2, 2))
        path[:3, :, 0] = np.array([0.39, 0.5, 0.75])[:, None]
        path[3:12, 1] = path[3:12, 0] + 0.01 * (path[3:12, 1] - path[3:12, 0])
        a, b = _directional(groups, path), _directional(separate, path)
        for left, right in (
            (a.width, b.width),
            (a.scale, b.scale),
            (a.shift, b.shift),
            (a.bend.lo, b.bend.lo),
            (a.bend.hi, b.bend.hi),
        ):
            assert_allclose(left, right, rtol=1e-12, atol=1e-13)
