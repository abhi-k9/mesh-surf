"""Domain-restricted evaluations and conforming, indexed triangulations."""

import unittest
from collections import Counter

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
)

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph, rings
    from .test_partition import cylinder
    from .test_singular import saddle
    from .test_spatial import bowl, mixed, plane, sheet
    from .test_tracing import cut, strip
else:
    from test_g2 import cube
    from test_isolation import graph, rings
    from test_partition import cylinder
    from test_singular import saddle
    from test_spatial import bowl, mixed, plane, sheet
    from test_tracing import cut, strip


def partition(s, tool, **options):
    return surface_regions(s, intersection_graph(s, tool, **options))


def whole(s):
    return TrimmedSurface(s, partition(s, plane((0, 0, -2))), keep=0)


class TrimTests(unittest.TestCase):
    def check_mesh(self, view, **options):
        m = view.tessellate(**options)
        self.assertFalse(m.truncated)
        self.assertLessEqual(m.max_error, options.get("chord_tolerance", 1e-3))
        for array in (m.triangles, m.vertices, m.uv, m.charts, m.regions, m.boundary_edges):
            self.assertFalse(array.flags.writeable)
        a, b, c = m.uv.transpose(1, 2, 0)
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        self.assertTrue((d > 0).all())
        self.assertAlmostEqual(d.sum() / 2, sum(r.uv_area for r in view.regions), places=12)
        left = m.triangles.ravel()
        right = m.triangles[:, [1, 2, 0]].ravel()
        directed = Counter(zip(left, right))
        self.assertEqual(max(directed.values()), 1)
        expected = {(x, y) for x, y in directed if (y, x) not in directed}
        self.assertEqual(set(map(tuple, m.boundary_edges)), expected)
        for chart in np.unique(m.charts):
            rows = m.charts == chart
            args = () if chart == -1 else (int(chart),)
            uv = m.uv[rows]
            u, v = uv.transpose(2, 0, 1)
            assert_allclose(
                view.point(*args, u, v), m.vertices[m.triangles[rows]], atol=2e-12, rtol=0
            )
            self.assertTrue(view.contains(*args, *uv.mean(axis=1).T).all())
            pairs = m.triangles[rows]
            boundary = [[(x, y) in expected for x, y in zip(t, t[[1, 2, 0]])] for t in pairs]
            mid = (uv + uv[:, [1, 2, 0]]) * 0.5
            assert_array_equal(view.on_boundary(*args, *mid.transpose(2, 0, 1)), boundary)
        return m

    def test_trimmed_basis_derivatives(self):
        s = plane()
        r = partition(s, bowl(-0.04))
        view = TrimmedSurface(s, r, keep=r.locate(0, 0))
        self.assertEqual(view.basis_derivatives(0, 0.2), s.basis_derivatives(0, 0.2))
        with self.assertRaisesRegex(ValueError, "outside"):
            view.basis_derivatives(0.33, 0.67)
        s.set_weight(0, 1.1)
        with self.assertRaisesRegex(ValueError, "stale"):
            view.basis_derivatives(0, 0.2)

    def test_closed_membership_vector_queries_and_hole(self):
        s = plane()
        r = partition(s, bowl(-0.04))
        outer = r.locate(0, 0)
        view = TrimmedSurface(s, r, keep=outer)
        self.assertTrue(view.contains(0, 0))
        self.assertTrue(view.on_boundary(0, 0.25))
        self.assertFalse(view.contains(0.33, 0.67))
        self.assertFalse(view.contains(-1e-16, 0.2))
        self.assertFalse(view.on_boundary(0.33, 0.67))
        span = view.regions[0].holes[0].spans[0]
        edge = np.mean(span.uv[:2], axis=0)
        self.assertEqual(len(r.locate(*edge)), 2)
        for i in range(2):
            side = TrimmedSurface(s, r, keep=i)
            self.assertIs(side.contains(*edge), True)
            self.assertIs(side.on_boundary(*edge), True)
        x, y = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 42))
        mask = view.contains(x[:1], y[:, :1])
        expected = [outer[0] in r.locate(a, b) for a, b in zip(x.ravel(), y.ravel())]
        assert_array_equal(mask.ravel(), expected)
        with self.assertRaisesRegex(ValueError, "outside"):
            view.normal(x, y)
        assert_array_equal(view.point(x[mask], y[mask]), s.point(x[mask], y[mask]))
        self.assertEqual(view.point([], []).shape, (0, 3))
        m = self.check_mesh(view)
        self.assertEqual(len(m.vertices), len(m.boundary_edges))
        self.assertTrue((m.charts == -1).all())

    def test_one_sided_rational_queries_and_native_uv(self):
        s = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 0.5), (1, 0))],
            weights=[[1, 1], [2, 2], [1, 1]],
            degree=1,
            knots=([-2, -2, 1, 4, 4], [4, 4, 4.001, 4.001]),
        )
        view = whole(s)
        self.assertFalse(view.on_boundary(1, 4.0005))
        self.assertFalse(np.allclose(view.normal(1, 4.0005), view.normal(1, 4.0005, side="-+")))
        for side in ("++", "-+"):
            args = (1, 4.0005)
            self.assertEqual(view.basis(*args, side=side), s.basis(*args, side=side))
            for name in ("normal", "derivatives", "shape_operator", "principal_curvatures"):
                assert_array_equal(
                    getattr(view, name)(*args, side=side), getattr(s, name)(*args, side=side)
                )
            assert_array_equal(
                view.diagnostics(*args, side=side, offset=0.1).normal, s.normal(*args, side=side)
            )
        self.check_mesh(view, chord_tolerance=0.005)

    def test_multiple_selected_regions_and_second_sheet(self):
        a, s = saddle(), plane()
        g = intersection_graph(a, s)
        result = surface_regions(s, g, side="second")
        self.assertEqual(len(result.regions), 4)
        view = TrimmedSurface(s, result, keep=[0, 1, 0, 2, 3])
        self.assertEqual(view.regions, result.regions)
        self.assertTrue(view.on_boundary(0.287, 0.621))
        m = self.check_mesh(view)
        self.assertEqual(set(m.regions), set(range(4)))
        self.assertEqual(
            len(m.vertices), sum(len(set(m.triangles[m.regions == i].flat)) for i in range(4))
        )

    def test_nested_and_touching_holes(self):
        s = plane()
        tools = [
            (
                rings((0.44, 0.52, 0.09), (0.44, 0.52, 0.32)),
                {"isolate": True, "max_depth": 8},
                (0.6, 0.52),
                1,
            ),
            (
                graph(lambda u, v: (v - 0.5) ** 2 + (u - 0.5) ** 2 * ((u - 0.5) ** 2 - 0.36**2), 4),
                {},
                (0.1, 0.1),
                2,
            ),
        ]
        for tool, options, point, holes in tools:
            r = partition(s, tool, chord_tolerance=0.0002, **options)
            view = TrimmedSurface(s, r, keep=r.locate(*point))
            self.assertEqual(len(view.regions[0].holes), holes)
            m = self.check_mesh(view)
            self.assertFalse(view.tessellate(max_triangles=len(m.triangles)).truncated)

    def test_cut_along_a_seam_and_shared_corner(self):
        s = strip()
        tool = plane((1, 0, -0.5), (0, 1, 0), (0, 0, 1))
        r = partition(s, tool)
        view = TrimmedSurface(s, r, keep=r.locate(0.5, 0.5, chart=0))
        self.assertFalse(view.contains(1, 0.1, 0.6))
        self.assertTrue(view.contains(1, 0, 0.6))
        t = np.linspace(0, 1, 101)
        self.assertTrue(view.contains(1, 0, t).all())
        self.assertTrue(view.on_boundary(1, 0, t).all())
        self.assertTrue(view.on_boundary(1, 0, 0.6))
        assert_allclose(view.point(1, 0, 0.6), view.point(0, 1, 0.6))
        m = self.check_mesh(TrimmedSurface(s, r, keep=[0, 1]))
        self.assertFalse(
            set(m.triangles[m.charts == 0].flat) & set(m.triangles[m.charts == 1].flat)
        )
        s = SplineMesh(
            [(i / 2, j / 2, 0) for j in range(3) for i in range(3)],
            [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)],
        )
        tool = graph(lambda u, v: (u - 0.5) ** 2 - (v - 0.5) ** 2, 2)
        r = partition(s, tool)
        for i in range(4):
            view = TrimmedSurface(s, r, keep=i)
            for c in range(4):
                args = c, 1 - c % 2, 1 - c // 2
                self.assertTrue(view.contains(*args))
                self.assertTrue(view.on_boundary(*args))
            self.check_mesh(view)

    def test_hole_crossing_an_uncut_seam(self):
        s = strip()
        tool = graph(lambda u, v: 4 * (u - 0.5) ** 2 + (v - 0.53) ** 2 - 0.3**2, 2)
        for i, x in tool.control_points.items():
            tool.set_control_point(i, x * [2, 1, 1])
        r = partition(s, tool)
        view = TrimmedSurface(s, r, keep=r.locate(0, 0.3, chart=0))
        self.assertFalse(view.contains(1, 0, 0.5))
        self.assertFalse(view.on_boundary(0, 1, 0.9))
        m = self.check_mesh(view)
        ids = [set(m.triangles[m.charts == c].flat) for c in (0, 1)]
        self.assertEqual(len(ids[0] & ids[1]), 4)

    def test_mixed_creased_mesh_and_closed_weighted_cube(self):
        s = mixed()
        h = s.set_crease(1, 2)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.08])
        r = partition(s, cut(0.35), chord_tolerance=0.001)
        view = TrimmedSurface(s, r, keep=(0, 1))
        m = self.check_mesh(view, chord_tolerance=0.003)
        self.assertEqual(set(m.charts), set(s.charts(0) + s.charts(1)))
        m = self.check_mesh(whole(cube()), chord_tolerance=0.004)
        self.assertEqual(m.boundary_edges.shape, (0, 2))
        self.assertEqual(len(m.vertices) - len(m.triangles) // 2, 2)

    def test_slit_and_overlapping_unrelated_charts(self):
        s = cylinder()
        r = partition(s, plane((0.5, 0, 0), (0, 0.45, 0), (0, 0, 1)))
        view = TrimmedSurface(s, r, keep=0)
        m = self.check_mesh(view, chord_tolerance=0.003)
        self.assertEqual(len(m.vertices) - (len(m.triangles) + len(m.boundary_edges)) // 2, 1)
        p = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        s = SplineMesh(p * 2, [(0, 1, 2, 3), (4, 5, 6, 7)])
        r = partition(s, plane((0, 0, -2)))
        m = self.check_mesh(TrimmedSurface(s, r, keep=[0, 1]))
        self.assertEqual(len(m.vertices), 8)

    def test_budgets_and_narrow_local_edit_between_samples(self):
        s = sheet()
        ids = s.insert_segment(0, "u", 0.39).created
        h = max(ids, key=lambda i: s.basis(0, 0.625, 0.5).get(i, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 4])
        view = whole(s)
        for options in ({"max_depth": 0}, {"max_triangles": 2}):
            m = view.tessellate(**options)
            self.assertTrue(m.truncated)
            self.assertGreater(m.max_error, 0.2)
            self.assertEqual(len(m.triangles), 2)
            assert_array_equal(m.vertices[:, 2], 0)
        m = self.check_mesh(view, chord_tolerance=0.002)
        self.assertGreater(m.vertices[:, 2].max(), 0.2)
        for options in (
            {"max_depth": -1},
            {"max_triangles": 1},
            {"chord_tolerance": 0},
            {"chord_tolerance": np.nan},
        ):
            with self.assertRaises(ValueError):
                view.tessellate(**options)

    def test_stale_inputs_and_failed_edits(self):
        a, b = plane(), plane((0, 0, 1))
        g = intersection_graph(a, b)
        r = surface_regions(a, g)
        view = TrimmedSurface(a, r, keep=0)
        m = view.tessellate()
        b.set_weight(1, 0.9)
        self.assertTrue(view.stale)
        self.assertEqual(len(m.triangles), 2)
        with self.assertRaisesRegex(ValueError, "no longer match"):
            surface_regions(a, g)
        with self.assertRaisesRegex(ValueError, "stale"):
            TrimmedSurface(a, r, keep=0)
        for query in (
            view.tessellate,
            lambda: view.contains(0.1, 0.2),
            lambda: view.point(0.1, 0.2),
        ):
            with self.assertRaisesRegex(ValueError, "stale"):
                query()
        for s, change in (
            (plane(), lambda s: s.edit_segment("u", 0.5, 0, 1)),
            (sheet(), lambda s: s.set_control_point(1, [1, 0, 1])),
            (sheet(), lambda s: s.set_weight(1, 2)),
            (sheet(), lambda s: s.insert_face_point(0)),
            (strip(), lambda s: s.set_crease(2, 3)),
        ):
            view = whole(s)
            with self.assertRaises(ValueError):
                s.set_weight(0, -1)
            self.assertFalse(view.stale)
            change(s)
            self.assertTrue(view.stale)
        s = strip()
        s.set_crease(2, 3)
        view = whole(s)
        s.set_crease(2, 3, False)
        self.assertTrue(view.stale)
        s = sheet()
        s.insert_face_point(0)
        view = whole(s)
        s.insert_face_point(0)
        self.assertTrue(view.stale)
        s = sheet()
        view = whole(s)
        s.insert_segment(0, "u", 0.39)
        self.assertTrue(view.stale)
        view = whole(s)
        s.insert_segment(0, "u", 0.39)
        self.assertFalse(view.stale)

    def test_invalid_or_tentative_selection(self):
        s = plane()
        r = partition(s, saddle(), isolate=True)
        self.assertTrue(r.regions and r.issues)
        with self.assertRaisesRegex(ValueError, "issues"):
            TrimmedSurface(s, r, keep=0)
        g = intersection_graph(s, plane((0, 0, 1)))
        for side in ("second", "both"):
            with self.assertRaisesRegex(ValueError, "original input"):
                surface_regions(s, g, side=side)
        r = partition(s, cut(0.4))
        with self.assertRaisesRegex(ValueError, "different surface"):
            TrimmedSurface(plane(), r, keep=0)
        for keep in ([], [-1], 2, [1.2]):
            with self.assertRaises(ValueError):
                TrimmedSurface(s, r, keep=keep)
        with self.assertRaises(ValueError):
            TrimmedSurface(s, r, keep=0).contains(np.nan, 0.1)
        with self.assertRaises(ValueError):
            whole(sheet()).contains(1, 0.5, 0.5)
