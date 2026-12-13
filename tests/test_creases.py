"""Knot constraints during triangulation and adaptive splitting."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplinePanel

if __package__:
    from .test_chart_batches import edited
    from .test_trim import whole
else:
    from test_chart_batches import edited
    from test_trim import whole


def ridge(k=0.37):
    return SplinePanel(
        [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (k, 1), (1, 0))],
        degree=1,
        knots=([0, 0, k, 1, 1], [0, 0, 1, 1]),
    )


def length(uv, axis, value):
    p = uv[..., axis] == value
    x = uv[..., 1 - axis]
    j = [1, 2, 0]
    return np.abs(x - x[:, j])[p & p[:, j]].sum()


class CreaseTests(unittest.TestCase):
    def test_off_center_ridge(self):
        s = ridge()
        view = whole(s)
        m = view.tessellate(conform_creases=True, bounded=True, normals=True, max_depth=0)
        self.assertFalse(m.truncated)
        self.assertLess(m.error_bound, 1e-10)
        u = m.uv[..., 0]
        self.assertFalse(((u.min(axis=1) < 0.37) & (u.max(axis=1) > 0.37)).any())
        self.assertAlmostEqual(length(m.uv, 0, 0.37), 2)
        for tri, n in zip(m.uv, m.corner_normals, strict=True):
            assert_allclose(n, np.broadcast_to(s.normal(*tri.mean(axis=0)), n.shape), atol=1e-13)
        with self.assertRaisesRegex(ValueError, "max_triangles"):
            view.tessellate(conform_creases=True, max_triangles=3)
        with self.assertRaisesRegex(TypeError, "conform_creases"):
            view.tessellate(conform_creases=1)

    def test_finite_crease_after_local_weight_edit(self):
        s, _ = edited()
        view = whole(s)
        for tol in (10, 0.02):
            m = view.tessellate(conform_creases=True, chord_tolerance=tol)
            self.assertFalse(m.truncated)
            self.assertAlmostEqual(length(m.uv[m.charts == 2], 0, 0.53125), 0.5)
            self.assertAlmostEqual(length(m.uv[m.charts != 2], 0, 0.53125), 0)
            self.assertEqual(len(np.unique(m.triangles)), len(m.vertices))
