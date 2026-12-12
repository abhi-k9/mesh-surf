"""Analytic tangencies, separate parameter sites and positive-area overlap."""

import unittest
from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplineMesh, SplinePanel, singular_intersections

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph
    from .test_spatial import bowl, mixed, plane, sheet, site_point
else:
    from test_g2 import cube
    from test_isolation import graph
    from test_spatial import bowl, mixed, plane, sheet, site_point


def square(x):
    return np.array([x * x, x * x - x, (1 - x) ** 2])


def saddle():
    return graph(lambda u, v: (u - 0.287) * (v - 0.621), 1)


class SingularTests(unittest.TestCase):
    def points(self, a, b, **kwargs):
        r = singular_intersections(a, b, **kwargs)
        self.assertFalse(r.truncated)
        self.assertFalse(r.regions)
        self.assertFalse(r.unresolved)
        for p in r.points:
            hit = p.contact
            assert_allclose(site_point(a, hit.first), hit.first.point, atol=1e-13)
            assert_allclose(
                site_point(b if b is not None else a, hit.second), hit.second.point, atol=1e-13
            )
            self.assertLessEqual(hit.distance, 1e-10)
            self.assertLessEqual(p.normal_sine, 1e-10)
            for v in p.directions:
                self.assertAlmostEqual(np.linalg.norm(v), 1.0)
        return r.points

    def regions(self, a, b, **kwargs):
        r = singular_intersections(a, b, **kwargs)
        self.assertFalse(r.truncated)
        self.assertFalse(r.points)
        self.assertFalse(r.unresolved)
        for region in r.regions:
            self.assertGreaterEqual(len(region.boundary), 3)
            self.assertLessEqual(region.deviation_bound, 1e-10)
            for hit in region.boundary:
                self.assertLessEqual(hit.distance, region.deviation_bound)
                assert_allclose(
                    site_point(a, hit.first), site_point(b, hit.second), rtol=0, atol=1e-11
                )
        return r.regions

    def test_off_center_crossing_and_orientation(self):
        for p in (plane(), plane((1, 0, 0), (-1, 0, 0))):
            for a, b in ((saddle(), p), (p, saddle())):
                (q,) = self.points(a, b, max_depth=0)
                self.assertEqual(q.kind, "branch")
                assert_allclose(q.contact.first.point, [0.287, 0.621, 0], atol=1e-14)
                assert_allclose(np.abs(q.directions).sum(axis=0), [1, 1, 0], atol=1e-14)

    def test_nonorthogonal_null_lines(self):
        (q,) = self.points(graph(lambda u, v: (u - 0.37) ** 2 - 4 * (v - 0.68) ** 2, 2), plane())
        self.assertEqual(q.kind, "branch")
        assert_allclose(q.contact.first.uv, [0.37, 0.68], rtol=0, atol=1e-13)
        assert_allclose(sorted(v[0] / v[1] for v in q.directions), [-2, 2])

    def test_isolated_and_repeated_knot(self):
        s = bowl(0)
        s.edit_segment("u", 0.33, 0, 1, continuity=0)
        (p,) = self.points(s, plane())
        self.assertEqual(p.kind, "isolated")
        self.assertFalse(p.directions)
        assert_allclose(p.contact.first.uv, [0.33, 0.67], rtol=0, atol=1e-13)
        # The same point belongs to all four half-cells of a single mesh chart.
        (p,) = self.points(sheet(), graph(lambda u, v: (u - 0.5) ** 2 + (v - 0.5) ** 2, 2))
        self.assertEqual(p.contact.first.chart, 0)

    def test_two_singularities_in_one_cell(self):
        for fn, kind in (
            (lambda u, v: ((u - 0.17) * (u - 0.60)) ** 2 + (v - 0.44) ** 2, "isolated"),
            (lambda u, v: (u - 0.17) * (u - 0.60) * (v - 0.44), "branch"),
        ):
            s = graph(fn, 4)
            a, b = sorted(self.points(s, plane()), key=lambda p: p.contact.first.uv)
            for x, q in zip([0.17, 0.60], [a, b]):
                self.assertEqual(q.kind, kind)
                assert_allclose(q.contact.first.uv, [x, 0.44], atol=1e-11, rtol=0)

    def test_tangent_line_and_higher_order_contact_remain_uncertain(self):
        for power, expected in ((2, 1), (4, 0)):
            s = graph(lambda u, v, power=power: (u - 0.5) ** power, power)
            r = singular_intersections(s, plane())
            self.assertTrue(r.unresolved)
            self.assertFalse(r.regions)
            (q,) = r.points
            self.assertEqual(q.kind, "tangent")
            self.assertEqual(len(q.directions), expected)
            if expected:
                assert_allclose(np.abs(q.directions[0]), [0, 1, 0], atol=1e-13)

    def test_regular_crossing_and_positive_gap_are_not_singular_points(self):
        self.assertFalse(self.points(plane(), plane(b=(0, 1, 1e-6))))
        self.assertFalse(self.points(cube(), plane((0, 0, 0.5))))
        for b in (bowl(1e-9), plane((0, 0, 1e-9))):
            r = singular_intersections(plane(), b, tolerance=0.001, max_depth=2)
            self.assertFalse(r.points or r.regions)
        self.assertFalse(self.points(mixed(), None))

    def test_true_self_branch_and_chart_order(self):
        xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
        s = SplineMesh(
            [(u, v, 0) for u, v in xy] + [(u, v, (u - 0.287) * (v - 0.621)) for u, v in xy],
            [(0, 1, 2, 3), (4, 5, 6, 7)],
        )
        (q,) = self.points(s, None, first_charts=[1], second_charts=[0])
        self.assertEqual(q.kind, "branch")
        self.assertEqual((q.contact.first.chart, q.contact.second.chart), (1, 0))
        assert_allclose(q.contact.first.uv, [0.287, 0.621])

    def test_affine_polygon_and_edge_only_contact(self):
        a = plane()
        b = plane((0.5, -0.25, 0), (0.75, 0.75, 0), (-0.75, 0.75, 0))
        (r,) = self.regions(a, b)
        self.assertEqual(len(r.boundary), 8)
        x, y = np.array([q.first.uv for q in r.boundary]).T
        self.assertAlmostEqual(0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1)), 0.875)
        for offset in ((1, 0, 0), (1, 1, 0)):
            r = singular_intersections(plane(), plane(offset))
            self.assertFalse(r.regions)
            self.assertTrue(r.unresolved)

    def test_weighted_uv_permutations_and_independent_refinement(self):
        u, v = np.mgrid[0:1:3j, 0:1:3j]
        xyz = np.stack([u, v, square(0.23)[:, None] + square(0.45)[None, :]], axis=2)
        weights = 1 + 0.4 * u + 0.7 * v
        a = SplinePanel(xyz, degree=2, weights=weights)
        for swap, du, dv in product((False, True), (1, -1), (1, -1)):

            def permute(x, swap=swap, du=du, dv=dv):
                return (x.swapaxes(0, 1) if swap else x)[::du, ::dv]

            b = SplinePanel(permute(xyz), degree=2, weights=1.2 * permute(weights))
            b.edit_segment("u", 0.4, 0, 1)
            regions = self.regions(a, b)
            self.assertEqual(len(regions), 2)
            for r in regions:
                basis = np.array([0.18, 0.32, 0.27, 0.23])
                left = basis @ np.array([p.first.uv for p in r.boundary])
                right = basis @ np.array([p.second.uv for p in r.boundary])
                assert_allclose(a.point(*left), b.point(*right), rtol=0, atol=1e-13)

    def test_equal_corners_and_center_are_insufficient_for_area(self):
        # This quartic agrees along both u boundaries and at u=1/2.
        s = graph(lambda u, v: u * (1 - u) * (u - 0.5) ** 2, 4)
        r = singular_intersections(s, plane())
        self.assertFalse(r.regions)
        self.assertTrue(r.unresolved)

    def test_edited_cage_copy_avoids_spurious_seam_contacts(self):
        a, b = cube(), cube()
        for m in (a, b):
            handle = m.insert_edge_point(0, 1)
            m.set_control_point(handle, m.control_points[handle] + [0, 0.03, 0])
            m.set_weight(handle, 1.3)
        self.assertEqual(len(self.regions(a, b)), 24)
        selected = self.regions(a, b, first_charts=[2])
        self.assertEqual(len(selected), 4)
        self.assertEqual({h.first.chart for r in selected for h in r.boundary}, {2})

    def test_weighted_vertex_edit_and_contact_plateau(self):
        def edited(curvature):
            s = SplineMesh(
                [
                    (i / 2, j / 2, -curvature * ((i - 1) ** 2 + (j - 1) ** 2))
                    for j in range(3)
                    for i in range(3)
                ],
                [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)],
            )
            h = s.insert_vertex_point(4)
            s.set_control_point(h, [0.5, 0.5, 0.2])
            s.set_weight(h, 1.3)
            return s, plane((0, 0, s.point(0, 1, 1)[2]))

        # The same isolated touch has four distinct chart addresses.
        points = self.points(*edited(0.25))
        self.assertEqual(len(points), 4)
        self.assertEqual({p.contact.first.chart for p in points}, set(range(4)))
        for p in points:
            self.assertEqual(p.kind, "isolated")
            assert_allclose(p.contact.second.uv, [0.5, 0.5], rtol=0, atol=1e-12)

        # The compact profile has a flat top. Near its boundary a small
        # residual alone can be misleading about the contact type.
        result = singular_intersections(*edited(0))
        self.assertTrue(result.unresolved)
        self.assertFalse(result.regions)
        self.assertEqual({p.kind for p in result.points}, {"tangent"})

    def test_rank_loss_and_budget(self):
        s = plane(b=(0, 0, 0))
        r = singular_intersections(s, plane(), max_depth=0)
        self.assertTrue(r.unresolved)
        self.assertFalse(r.points or r.regions)
        r = singular_intersections(bowl(0), plane(), max_pairs=0)
        self.assertTrue(r.truncated)
        self.assertEqual(r.pairs_checked, 0)
        for kw in ({"max_depth": -1}, {"max_pairs": 0.5}, {"tolerance": np.nan}):
            with self.assertRaises(ValueError):
                singular_intersections(plane(), plane(), **kw)
        with self.assertRaises(TypeError):
            singular_intersections("surface")
