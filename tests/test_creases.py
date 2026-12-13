"""Knot constraints during triangulation and adaptive splitting."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)

if __package__:
    from .test_chart_batches import edited
    from .test_spatial import bowl
    from .test_sync import views, wall
    from .test_trim import whole
else:
    from test_chart_batches import edited
    from test_spatial import bowl
    from test_sync import views, wall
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
        self.assertIsNone(view.tessellate(chord_tolerance=2).crease_edges)
        self.assertEqual(m.crease_edges.shape, (1, 2))
        self.assertFalse(m.crease_edges.flags.writeable)
        assert_allclose(m.vertices[m.crease_edges[0], 0], 0.37)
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
            self.assertTrue((m.crease_edges[:, 0] < m.crease_edges[:, 1]).all())
            edges = {tuple(e) for e in m.crease_edges}
            self.assertEqual(len(edges), len(m.crease_edges))
            self.assertGreaterEqual(len(edges), 3)
            self.assertTrue(edges.isdisjoint(tuple(sorted(e)) for e in m.boundary_edges))
            if tol == 10:
                # Two halves of the cage edge and two pieces of the local interval.
                self.assertEqual(len(edges), 4)
            self.assertEqual(len(np.unique(m.triangles)), len(m.vertices))

    def test_grid_minimal_count_and_uv_orientation(self):
        n = 9
        controls = [[[x, y, 0] for y in range(n)] for x in range(n)]
        knots = [np.r_[a, np.linspace(a, b, n), b] for a, b in ((-2, 7), (13, 15))]
        view = whole(SplinePanel(controls, degree=1, knots=knots))
        limit = 2 * (n - 1) ** 2
        mesh = view.tessellate(conform_creases=True, max_depth=0, max_triangles=limit)
        self.assertFalse(mesh.truncated)
        self.assertEqual(len(mesh.triangles), limit)
        self.assertEqual(len(mesh.vertices), n * n)
        self.assertEqual(len(mesh.boundary_edges), 4 * (n - 1))
        assert_allclose(np.linalg.det(mesh.uv[:, 1:] - mesh.uv[:, :1]), 18 / (n - 1) ** 2)
        with self.assertRaisesRegex(ValueError, "max_triangles"):
            view.tessellate(conform_creases=True, max_triangles=limit - 1)

    def test_constrained_seam_reuses_crease_contact_in_both_orders(self):
        k = 0.37
        base = SplinePanel(
            [[[x, y, 0] for y in (0, 1)] for x in (0, k, 1)],
            degree=1,
            knots=([0, 0, k, 1, 1], [0, 0, 1, 1]),
        )
        cutter = wall()
        for a, b in ((base, cutter), (cutter, base)):
            pair = views(a, b, intersection_graph(a, b), (0.1, 0.1), (0.1, 0.1))
            result = synchronize_trims(*pair, conform_creases=True, bounded=True, normals=True)
            self.assertFalse(result.issues)
            self.assertEqual(len(result.seams), 2)
            self.assertIs(result.first.vertices, result.second.vertices)
            face = result.first if a is base else result.second
            self.assertTrue(len(face.crease_edges))
            assert_allclose(face.vertices[face.crease_edges, 0], k, atol=1e-12)
            other = result.second if a is base else result.first
            self.assertEqual(other.crease_edges.shape, (0, 2))
            self.assertAlmostEqual(length(face.uv, 0, k), 0.8)
            common = set.intersection(*(set(edge.vertices) for edge in result.seams))
            self.assertEqual(len(common), 1)
            assert_allclose(face.vertices[common.pop()], [k, 0.4, 0], atol=1e-12)
            for mesh in (result.first, result.second):
                boundary = {tuple(sorted(p)) for p in mesh.boundary_edges}
                for seam in result.seams:
                    for p in zip(seam.vertices[:-1], seam.vertices[1:], strict=True):
                        self.assertIn(tuple(sorted(p)), boundary)
            bad = synchronize_trims(*pair, conform_creases=True, max_triangles=12)
            self.assertEqual(bad.issues[0].reason, "mesh_limit")
            self.assertIsNone(bad.first)
            self.assertIsNone(bad.second)
            with self.assertRaisesRegex(TypeError, "conform_creases"):
                synchronize_trims(*pair, conform_creases="yes")

    def test_decimal_local_endpoint_on_an_internal_diagonal(self):
        for x, start, end in ((0.1, 0.5, 0.9), (0.2, 0.4, 0.8), (0.1 + 1e-8, 0.5, 0.9)):
            s = SplinePanel([[[i / 12, j / 12, 0] for j in range(13)] for i in range(13)])
            s.edit_segment("u", x, start, end, continuity=0)
            m = whole(s).tessellate(conform_creases=True, max_depth=0, chord_tolerance=1)
            self.assertFalse(m.truncated)
            self.assertAlmostEqual(length(m.uv, 0, x), 2 * (end - start))
            det = np.linalg.det(m.uv[:, 1:] - m.uv[:, :1])
            self.assertAlmostEqual(det.sum(), 2)
            self.assertGreater(det.min(), 0)
            ends = m.triangles[(m.uv[..., 0] == x) & (m.uv[..., 1] == end)]
            self.assertEqual(len(set(ends)), 1)
            self.assertEqual(len(m.triangles), 6 if x in (0.1, 0.2) else 8)

    def test_constraint_stops_at_both_banks_of_a_hole(self):
        k = 0.37
        s = SplinePanel(
            [[[x, y, 0] for y in (0, 1)] for x in (0, k, 1)],
            degree=1,
            knots=([0, 0, k, 1, 1], [0, 0, 1, 1]),
        )
        report = surface_regions(s, intersection_graph(s, bowl(-0.04)))
        view = TrimmedSurface(s, report, keep=report.locate(0, 0))
        m = view.tessellate(conform_creases=True)
        self.assertFalse(m.truncated)
        retained = 1 - 2 * np.sqrt(0.04 - (k - 0.33) ** 2)
        self.assertAlmostEqual(length(m.uv, 0, k), 2 * retained, places=8)
        self.assertTrue(view.contains(*m.uv.mean(axis=1).T).all())
