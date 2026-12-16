"""Checks for repeated local edits on weighted mixed control meshes."""

import unittest

import numpy as np

from mesh_surf import SplineMesh, plan_control_moves


def nested(level=2):
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
    )
    for i in range(level):
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 1e-4 * 16**-i])
    return s


def translation(s, dz=0.001):
    return plan_control_moves(s, {k: [0, 0, dz] for k in s.control_points}, relative=True)


class NestedTests(unittest.TestCase):
    def test_matching_roots(self):
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._motion import displacement

        s = nested()
        delta = displacement(translation(s))
        a, b = (
            native_cells(q, [4], q._origin, second_order=False, overlay=other)[4][2]
            for q, other in ((s, delta), (delta, s))
        )
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1][0, 0][..., 3], b[1][0, 0][..., 3])
        for i in translation(s).check_motion(allow_poles=True, max_depth=5).issues:
            self.assertEqual((i.bounds.u1, i.bounds.v1), (1, 1))

    def test_nested_rigid_translation(self):
        for depth in (2, 3):
            s = nested(depth)
            move = translation(s)
            report = move.check_motion(
                allow_poles=True, max_depth=9, max_angle=2e-5, min_area_ratio=0.9999
            )
            self.assertTrue(report.clear)
            self.assertLess(report.boxes_checked, 200)
            self.assertFalse(move.check_motion().clear)
            collapse = plan_control_moves(
                s, {i: [0, 0, 0.001] - p for i, p in s.control_points.items()}
            )
            self.assertFalse(collapse.check_motion(allow_poles=True, max_depth=1).clear)

    def test_nested_motion_search_reuse(self):
        from unittest.mock import patch

        from mesh_surf._cell_bounds import native_cells

        s = nested()
        move = plan_control_moves(s, {6: [0, 0, 0.01]}, relative=True)
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as calls:
            result = move.limit_motion(steps=4, allow_poles=True, max_depth=1)
        self.assertEqual(result.trials, 5)
        self.assertEqual(sum(c.args[0] is s for c in calls.call_args_list), 1)
        self.assertEqual(result.check, result.move.check_motion(allow_poles=True, max_depth=1))

    def test_union_of_active_spans(self):
        from mesh_surf._detail import Window
        from mesh_surf._mesh_bounds import Cell
        from mesh_surf._pole import polynomial, profile_cells

        root = Cell(0, 0.5, 0, 0.5)
        a, b = [
            ([(Window((x, x), (v, v)), 0, np.ones(4))], (0, 0), None, False)
            for x, v in [(0, 4), (0.5, -4)]
        ]
        net = np.ones((4, 4, 4))
        pieces = profile_cells(root, a, b)
        self.assertEqual(len(pieces), 64)
        self.assertEqual(pieces, profile_cells(root, b, None, a, b))
        for cell in pieces:
            for ctx in a, b:
                self.assertIsNotNone(polynomial(net, cell, ctx))
        self.assertEqual(sum((x - u) * (y - v) for u, x, v, y in pieces), 0.25)

    def test_span_cover_of_dormant_handle(self):
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._lr import Cell
        from mesh_surf._motion import displacement
        from mesh_surf._motion_bounds import _cubic_box, _motion_spans

        s = nested(1)
        h = s.insert_face_point(1)
        m = plan_control_moves(s, {h: [0, 0, 0.0001]}, relative=True)
        d = displacement(m)
        fields = [
            native_cells(q, [4], q._origin, second_order=False, overlay=other)
            for q, other in ((s, d), (d, s))
        ]
        spans = list(_motion_spans(fields, 4, Cell(0.5, 1, 0.5, 1)))
        self.assertEqual(sum((x - u) * (y - v) for u, x, v, y in spans), 0.25)
        self.assertIn(Cell(0.984375, 1, 0.984375, 1), spans)
        for span in spans:
            a, b = [_cubic_box(data[4][2], span) for data in fields]
            np.testing.assert_array_equal(a[..., 3], b[..., 3])

    def test_split_profiles_at_depth_zero(self):
        m = translation(nested(3))
        self.assertFalse(m.check_motion(allow_poles=True).clear)
        self.assertFalse(m.check_motion(split_profiles=True).clear)
        r = m.check_motion(allow_poles=True, split_profiles=True)
        self.assertTrue(r.clear and not r.budget_exhausted)
        self.assertLess(r.angle_upper, 2e-5)
        less = m.check_motion(allow_poles=True, split_profiles=True, max_boxes=30)
        self.assertTrue(less.budget_exhausted and not less.clear)
        self.assertLessEqual(less.boxes_checked, 30)
        with self.assertRaises(TypeError):
            m.check_motion(split_profiles=1)

    def test_profile_budget_stops_before_materialization(self):
        from unittest.mock import patch

        from mesh_surf._lr import Cell
        from mesh_surf._motion_bounds import _seed_profiles

        box = Cell(0.5, 1, 0.5, 1)

        def candidates(*args):
            yield Cell(0.5, 0.75, 0.5, 1)
            yield Cell(0.75, 1, 0.5, 1)
            raise AssertionError("read past the budget sentinel")

        with patch("mesh_surf._motion_bounds._motion_spans", candidates):
            self.assertEqual(_seed_profiles(None, 4, [box], 0), ([box], True))
        check = translation(nested(1)).check_motion(
            split_profiles=True, allow_poles=True, max_boxes=2**70
        )
        self.assertTrue(check.clear)

    def test_separate_constant_profile_contributions(self):
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._lr import Cell
        from mesh_surf._pole import profile_factors

        s = nested(3)
        ctx = native_cells(s, [4], s._origin)[4][2][2]

        def factors(start):
            return profile_factors(Cell(start, 1, start, 1), ctx.details, (4, 4))

        self.assertIsNone(factors(0.5))
        self.assertEqual([c for c, _ in factors(1 - 2**-9)], [1.0, 1.0, 1.0])
        off = profile_factors(Cell(0.5, 0.625, 0.5, 0.625), ctx.details, (4, 4))
        self.assertEqual(off, [])

    def test_corner_polynomial_with_weight_edits(self):
        from mesh_surf._bezier import bernstein
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._lr import Cell
        from mesh_surf._pole import corner_polynomial, tangent_net

        s = nested(5)
        s.set_weight(9, 0.81)
        ctx = native_cells(s, [4], s._origin)[4][2][2]
        base = s._net((4, 2))[0, 0]
        width = 2.0**-12

        def mid(h):
            u, v = h.shape[:2]
            return np.einsum(
                "i,j,ijk->k",
                bernstein(np.array([0.5]), u - 1)[0],
                bernstein(np.array([0.5]), v - 1)[0],
                h,
            )

        for i in range(4):
            box = Cell(1 - (i + 1) * width, 1 - i * width, 1 - width, 1)
            net = corner_polynomial(base, box, (1, 1), ctx.details)
            jet = s.derivatives(4, 1 - (i + 0.5) * width, 1 - 0.5 * width)
            for axis, d in enumerate(jet[1:3]):
                ref = mid(tangent_net(net, axis)) / mid(net)[3] ** 2 / width
                np.testing.assert_allclose(ref, d, atol=1e-11)
        self.assertIsNone(corner_polynomial(base, Cell(0.5, 0.625, 0.5, 0.625), (1, 1), None))

    def test_deeply_edited_cone(self):
        from mesh_surf import normal_cone

        s = nested(8)
        profile = np.r_[0.0, np.geomspace(1e-11, 0.5, 80)]
        for f, _, _ in s.poles[0].sites:
            cone = normal_cone(s, (0.5, 1, 0.5, 1), chart=f, allow_poles=True)
            self.assertLess(cone.half_angle, 0.25)
            n = s.normal(f, 1 - profile[:, None], 1 - profile)
            turn = np.arctan2(np.linalg.norm(np.cross(n, cone.axis), axis=-1), n @ cone.axis)
            self.assertLessEqual(turn.max(), cone.half_angle)

    def test_deep_motion_and_collapse(self):
        s = nested(8)
        limits = {"allow_poles": True, "split_profiles": True, "max_boxes": 500}
        r = translation(s).check_motion(**limits)
        self.assertTrue(r.clear)
        self.assertGreater(r.area_lower, 0.999)
        self.assertLess(r.angle_upper, 0.001)
        p = plan_control_moves(s, {k: -x for k, x in s.control_points.items()})
        self.assertFalse(p.check_motion(**limits).clear)

    def test_spatial_direction_snapshot(self):
        from mesh_surf._adjacency import shared_boundary
        from mesh_surf._spatial import roots

        s = nested(6)
        p = next(q for q in roots(s, [4]) if q.cell.u1 == q.cell.v1 == 1)
        old = s.point(4, 1, 1)
        s.set_control_point(2, [1, 1, 1])
        p = p.children[3].children[3]
        np.testing.assert_array_equal(p.direction_net[-1, -1, :3], 0)
        q = p.polynomial[-1, -1]
        np.testing.assert_allclose(q[:3] / q[3] + s._origin, old)
        self.assertTrue(shared_boundary(p, p))

    def test_piecewise_contact_exclusion(self):
        for level in (1, 3, 5):
            s = nested(level)
            check = translation(s).check_collisions(include_neighbors=True, max_depth=0)
            self.assertTrue(check.clear)
        s = nested(1)
        inverse = plan_control_moves(s, {i: -p for i, p in s.control_points.items()})
        self.assertFalse(inverse.check_collisions(include_neighbors=True).clear)

    def test_aligned_contact_parts_for_activation(self):
        from mesh_surf._sweep import sweeps

        s = nested(0)
        h = s.insert_face_point(1)
        m = plan_control_moves(s, {h: [0, 0, 0.001]}, relative=True)
        piece = next(
            p for p in sweeps(m, s._origin) if p.source.chart == 4 and p.cell.u1 == p.cell.v1 == 1
        )
        self.assertEqual(len(piece.start.direction_parts), 1)
        common = piece.start.paired_parts(piece.end)
        self.assertEqual(len(common), 25)
        for _, a, b in common:
            np.testing.assert_allclose(a[..., 3], b[..., 3], atol=1e-15, rtol=0)

    def test_edited_turn_over_time(self):
        s = nested(1)
        turn = plan_control_moves(s, {i: [-y, x, z] for i, (x, y, z) in s.control_points.items()})
        opts = {"include_neighbors": True, "max_depth": 1, "time_depth": 2}
        self.assertFalse(turn.check_collisions(include_neighbors=True).clear)
        from unittest.mock import patch

        from mesh_surf._sweep import _Section

        with patch.object(_Section, "_at", autospec=True, side_effect=_Section._at) as calls:
            report = turn.check_collisions(**opts)
            self.assertTrue(report.clear)
            self.assertLess(calls.call_count, 200)
        collapse = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        self.assertFalse(collapse.check_collisions(include_neighbors=True, time_depth=1).clear)

    def test_piecewise_boundary_directions(self):
        from mesh_surf._adjacency import _trace
        from mesh_surf._spatial import roots

        s = nested(1)
        p = next(q for q in roots(s, [4]) if q.cell.u1 == q.cell.v1 == 1)
        for k in range(4):
            trace = _trace(p, k)
            self.assertIsNotNone(trace)
            self.assertLessEqual(len(trace.lo), 25)
            self.assertTrue((trace.lo <= trace.hi).all())

    def test_combined_and_local_budget_agree(self):
        s = nested()
        p = translation(s)
        limits = {"allow_poles": True, "split_profiles": True}
        for budget in (20, 150):
            a = p.limit_motion(total_boxes=budget, **limits)
            b = p.limit_collisions(motion_limits=limits, total_boxes=budget)
            self.assertEqual(a.fraction, b.fraction)
            self.assertEqual(a.boxes_checked, b.boxes_checked)
            self.assertEqual(a.budget_exhausted, b.budget_exhausted)

    def test_extract_only_affected_quadrants(self):
        from unittest.mock import patch

        from mesh_surf._mesh_bounds import mesh_pieces

        s = nested(2)
        m = plan_control_moves(s, {6: [0, 0, 1e-7]}, relative=True)
        with patch("mesh_surf._spatial.mesh_pieces", wraps=mesh_pieces) as calls:
            r = m.check_motion(allow_poles=True, split_profiles=True)
        self.assertTrue(r.clear)
        self.assertEqual(calls.call_count, 6)
        self.assertEqual({c.args[1] for c in calls.call_args_list}, {(4, 2), (5, 2), (6, 2)})

    def test_profile_work_counts(self):
        m = translation(nested(1))
        opts = {"allow_poles": True, "split_profiles": True}
        r = m.check_motion(**opts)
        self.assertTrue(r.split_profiles)
        self.assertEqual(r.profile_boxes_added, 72)
        self.assertEqual(r.boxes_checked, r.profile_boxes_added + len(m.affected_windows()))
        self.assertEqual(r.profile_windows_skipped, 0)
        small = m.check_motion(max_boxes=len(m.affected_windows()), **opts)
        self.assertEqual(small.profile_boxes_added, 0)
        self.assertEqual(small.profile_windows_skipped, 3)
        for q in (m.scaled(0).check_motion(**opts), m.check_motion(max_boxes=1, **opts)):
            self.assertTrue(q.split_profiles)
            self.assertEqual(q.boxes_checked, 0)

    def test_tight_motion_on_passing_boxes(self):
        s = nested(5)
        move = plan_control_moves(s, {9: [0, 0, 1e-5 * 16**-4]}, relative=True)
        opts = {
            "split_profiles": True,
            "allow_poles": True,
            "max_angle": 0.05,
            "min_area_ratio": 0.95,
        }
        plain = move.check_motion(**opts)
        tight = move.check_motion(**opts, tighten=True)
        self.assertTrue(tight.clear and plain.clear)
        self.assertLess(tight.angle_upper, 0.0006)
        self.assertGreaterEqual(tight.area_lower, plain.area_lower)
        self.assertEqual(plain.boxes_checked, tight.boxes_checked)
        self.assertFalse(move.check_motion(tighten=True, split_profiles=True).clear)
        with self.assertRaises(TypeError):
            move.check_motion(tighten=1)
