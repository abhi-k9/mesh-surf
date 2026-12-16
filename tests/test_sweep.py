"""Bounds and contact checks along a straight cage drag."""

import unittest

import numpy as np

from mesh_surf import RefinementError, SplineMesh, plan_control_moves

if __package__:
    from .test_motion import square
    from .test_spline_mesh import mixed
else:
    from test_motion import square
    from test_spline_mesh import mixed


def plates(dz=2, *, gap=1):
    s = SplineMesh(
        [(x, y, z) for z in (0, gap) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]],
        [(0, 1, 2, 3), (4, 5, 6, 7)],
    )
    return plan_control_moves(s, {i: [0, 0, dz] for i in range(4)}, relative=True)


def translate(s, dz):
    return plan_control_moves(s, {i: [0, 0, dz] for i in s.control_points}, relative=True)


class SweepTests(unittest.TestCase):
    def test_world_bounds(self):
        s = square()
        p = plan_control_moves(s, {0: [0, 0, 3]}, relative=True)
        (box,) = p.swept_bounds()
        np.testing.assert_allclose(box.lower, [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(box.upper, [1, 1, 3])
        p.apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            p.swept_bounds()

    def test_nested_weighted_activation(self):
        s = mixed()
        for _ in range(3):
            h = s.insert_edge_point(1, 2)
        p = plan_control_moves(s, {h: [0, 0, 2]}, relative=True)
        boxes = p.swept_bounds()
        self.assertGreater(len(boxes), 28)
        for b in boxes:
            a, c, d, e = b.bounds
            args = (b.chart, (a + c) / 2, (d + e) / 2)
            point = s.point(*args) + 0.73 * p.offset_at(*args)
            self.assertTrue(np.all(point >= b.lower) and np.all(point <= b.upper))

    def test_distant_sheets(self):
        p = plates()
        report = p.check_collisions()
        self.assertFalse(report.clear)
        self.assertTrue(report.unresolved)
        self.assertTrue(plates(0.5).check_collisions().clear)
        self.assertTrue(p.check_collisions(max_pairs=0).truncated)
        self.assertFalse(p.check_collisions(max_pairs=0).clear)
        for bad in [-1, np.nan, np.inf, [2]]:
            with self.assertRaises(ValueError):
                p.check_collisions(tolerance=bad)

    def test_synchronized_times(self):
        report = plates().check_collisions(tolerance=0.02)
        for issue in report.unresolved:
            np.testing.assert_allclose(issue.interval, [0.49, 0.51], atol=1e-12)
        s = plates()._owner
        same = plan_control_moves(s, {i: [0, 0, 2] for i in range(8)}, relative=True)
        report = same.check_collisions()
        self.assertGreater(report.pairs_checked, 0)
        self.assertTrue(report.clear)
        self.assertFalse(plates(1).check_collisions(tolerance=0).clear)

    def test_tilted_parallel_planes(self):
        s = SplineMesh(
            [(x, y, x + z) for z in (0, 0.05) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]],
            [(0, 1, 2, 3), (4, 5, 6, 7)],
        )
        p = plan_control_moves(s, {i: [0.1, 0, 0.1] for i in range(4)}, relative=True)
        report = p.check_collisions()
        self.assertGreater(report.pairs_checked, 0)
        self.assertTrue(report.clear)
        self.assertFalse(p.check_collisions(tolerance=0.05).clear)

    def test_subdivide_saddles(self):
        s = SplineMesh(
            [(x, y, x * y + z) for z in (0, 0.04) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]],
            [(0, 1, 2, 3), (4, 5, 6, 7)],
        )
        p = plan_control_moves(s, {i: [0, 0, 0.001] for i in range(4)}, relative=True)
        self.assertFalse(p.check_collisions().clear)
        self.assertTrue(p.check_collisions(max_depth=3).clear)
        self.assertTrue(p.check_collisions(max_depth=3, max_pairs=2).truncated)

    def test_measure_crossing(self):
        p = plates(3)
        r = p.check_collisions(max_probes=1)
        self.assertEqual(r.probes, 1)
        (w,) = r.witnesses
        self.assertAlmostEqual(w.fraction, 1 / 3)
        self.assertLessEqual(w.contact.distance, r.tolerance)
        self.assertFalse(r.clear)
        for site in [w.contact.first, w.contact.second]:
            np.testing.assert_allclose(
                site.point, p.scaled(w.fraction).frame(site.chart, *site.uv).point, atol=1e-13
            )

    def test_off_center_contact(self):
        p = plates()
        s = p._owner
        p = plan_control_moves(s, {i: [0.67, 0, 2] for i in range(4)}, relative=True)
        result = p.check_collisions(max_probes=16)
        self.assertTrue(result.witnesses)
        for hit in result.witnesses:
            self.assertAlmostEqual(hit.fraction, 0.5)
            self.assertAlmostEqual(hit.contact.distance, 0, places=7)
            self.assertNotEqual(hit.contact.first.uv, hit.contact.second.uv)

    def test_collision_guard(self):
        p = plates()
        for report in [
            p.check_collisions(),
            p.check_collisions(max_pairs=0),
            p.check_collisions(max_probes=1),
        ]:
            with self.assertRaisesRegex(RefinementError, "collision"):
                p.apply(collision_guard=report)
            self.assertFalse(p.stale)
        q = p.scaled(0.25)
        guard = q.check_collisions()
        with self.assertRaisesRegex(ValueError, "collision"):
            p.apply(collision_guard=guard)
        self.assertTrue(guard.covers(q))
        q.apply(collision_guard=guard)
        self.assertFalse(guard.covers(q))
        self.assertTrue(p.stale)

    def test_checked_prefix(self):
        p = plates()
        r = p.limit_collisions(steps=6)
        self.assertEqual((r.fraction, r.rejected_fraction), (31 / 64, 0.5))
        self.assertTrue(r.check.covers(r.move))
        r.apply()
        self.assertTrue(p.stale)
        self.assertEqual(plates(0.1).limit_collisions().trials, 1)
        blocked = plates(gap=0).limit_collisions()
        self.assertEqual(blocked.rejected_fraction, 0)
        with self.assertRaises(RefinementError):
            blocked.apply()

    def test_affected_only(self):
        p = plates()
        self.assertFalse(p.check_collisions(affected_only=True).clear)
        s = plates(gap=0)._owner
        no_change = plan_control_moves(s, {0: [0, 0, 0]}, relative=True)
        self.assertFalse(no_change.check_collisions().clear)
        r = no_change.check_collisions(affected_only=True)
        self.assertTrue(r.affected_only and r.clear)
        with self.assertRaises(TypeError):
            p.check_collisions(affected_only=1)

    def test_stationary_obstacle(self):
        obstacle = square()
        translate(obstacle, 1).apply()
        p = translate(square(), 2)
        r = p.check_collisions(against=obstacle, max_probes=1)
        self.assertFalse(r.self_query)
        self.assertAlmostEqual(r.witnesses[0].fraction, 0.5)
        q = p.scaled(0.25)
        guard = q.check_collisions(against=obstacle)
        self.assertTrue(guard.clear and guard.covers(q))
        translate(obstacle, -1).apply()
        with self.assertRaises(ValueError):
            q.apply(collision_guard=guard)
        with self.assertRaises(ValueError):
            p.check_collisions(against=p._owner)

    def test_compose_guards(self):
        p = translate(square(), 2)
        obstacle = square()
        translate(obstacle, 1).apply()
        good = p.check_collisions()
        bad = p.check_collisions(against=obstacle)
        with self.assertRaises(RefinementError):
            p.apply(collision_guard=[good, bad])
        with self.assertRaises(ValueError):
            p.apply(collision_guard=[])
        self.assertFalse(p.stale)
        translate(obstacle, 3).apply()
        p.apply(
            guard=p.check_motion(), collision_guard=(good, p.check_collisions(against=obstacle))
        )
        self.assertTrue(p.stale)

    def test_two_moving_surfaces(self):
        a, b = square(), square()
        translate(b, 1).apply()
        p, q = translate(a, 2), translate(b, -1)
        r = p.check_pair(q, max_probes=1)
        self.assertTrue(r.paired and r.covers(p, q))
        self.assertFalse(r.covers(p))
        self.assertAlmostEqual(r.witnesses[0].fraction, 1 / 3)
        same = translate(b, 2)
        clear = p.check_pair(same)
        self.assertTrue(clear.clear)
        with self.assertRaises(ValueError):
            p.apply(collision_guard=clear)
        with self.assertRaises(ValueError):
            p.check_pair(p)
        q.apply()
        self.assertFalse(clear.covers(p, same))

    def test_paired_commit(self):
        a, b = square(), square()
        translate(b, 1).apply()
        p, q = translate(a, 2), translate(b, 2)
        bad = translate(b, -1)
        with self.assertRaises(RefinementError):
            p.apply_pair(bad, check=p.check_pair(bad))
        r = p.check_pair(q)
        with self.assertRaises(RefinementError):
            p.apply_pair(q, check=r, second_limits={"max_motion": 0.1})
        self.assertFalse(p.stale or q.stale)
        with self.assertRaises(ValueError):
            q.apply_pair(p, check=r)
        p.apply_pair(q, check=r, first_limits={"guard": p.check_motion()})
        self.assertTrue(p.stale and q.stale)
        self.assertEqual((a.point(0.5, 0.5)[2], b.point(0.5, 0.5)[2]), (2, 3))

    def test_paired_limit(self):
        a, b = square(), square()
        translate(b, 1).apply()
        p, q = translate(a, 2), translate(b, -1)
        r = p.limit_pair(q, steps=7)
        self.assertLess(r.fraction, 1 / 3)
        self.assertGreater(r.rejected_fraction, 1 / 3)
        self.assertTrue(r.check.covers(r.move, r.partner))
        r.apply()
        self.assertAlmostEqual(a.point(0.5, 0.5)[2], 2 * r.fraction)
        self.assertAlmostEqual(b.point(0.5, 0.5)[2], 1 - r.fraction)

    def test_total_budget(self):
        r = plates().limit_collisions(total_pairs=1, steps=20)
        self.assertEqual(r.pairs_checked, 1)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.fraction, 0)
        self.assertTrue(r.check.clear)
        a, b = square(), square()
        r = translate(a, 1).limit_pair(translate(b, -1), total_pairs=0)
        self.assertTrue(r.budget_exhausted and r.check.truncated)
        self.assertEqual(r.pairs_checked, 0)
        with self.assertRaises(ValueError):
            plates().limit_collisions(total_pairs=-1)

    def test_first_possible(self):
        p = plates()
        for probes in (0, 1, 16):
            r = p.check_collisions(max_probes=probes, tolerance=0.2)
            self.assertAlmostEqual(r.first_possible, 0.4)
            if probes:
                self.assertLessEqual(r.first_possible, r.earliest_witness.fraction)
                self.assertAlmostEqual(r.earliest_witness.fraction, 0.5)
            else:
                self.assertIsNone(r.earliest_witness)
        self.assertEqual(p.check_collisions(max_pairs=1).first_possible, 0)
        self.assertIsNone(plates(0.5).check_collisions().first_possible)

    def test_contact_seed_rechecks_both_sides(self):
        p = plates(3)
        r = p.limit_collisions(steps=14)
        self.assertEqual(r.trials, 4)
        self.assertLess(r.fraction, 1 / 3)
        self.assertGreater(r.rejected_fraction, 1 / 3)
        self.assertTrue(r.check.clear and r.check.covers(r.move))
        self.assertFalse(p.scaled(r.rejected_fraction).check_collisions().clear)

    def test_injective_along_motion(self):
        from mesh_surf._adjacency import shared_boundary
        from mesh_surf._sweep import sweeps

        s = square()
        for p, safe in [
            (translate(s, 1), True),
            (
                plan_control_moves(
                    s, {i: [-2 * x, -2 * y, 0] for i, (x, y, z) in s.control_points.items()}
                ),
                False,
            ),
        ]:
            (a,) = sweeps(p, s._origin)
            self.assertEqual(shared_boundary(a, a), safe)
            self.assertEqual(shared_boundary(a.children[0], a.children[1]), safe)

    def test_include_neighbors(self):
        s = square()
        p = plan_control_moves(
            s, {i: [-2 * x, -2 * y, 0] for i, (x, y, z) in s.control_points.items()}
        )
        self.assertTrue(p.check_collisions().clear)
        r = p.check_collisions(include_neighbors=True, max_depth=1, max_probes=8)
        self.assertTrue(r.include_neighbors)
        self.assertEqual(r.pairs_checked, 11)
        self.assertFalse(r.clear or r.witnesses)
        self.assertTrue(translate(s, 1).check_collisions(include_neighbors=True).clear)
        with self.assertRaises(ValueError):
            p.check_collisions(against=square(), include_neighbors=True)

    def test_explain_inconclusive_regions(self):
        s = square()
        p = plan_control_moves(s, {i: [-x, -y, 0] for i, (x, y, z) in s.control_points.items()})
        r = p.check_collisions(include_neighbors=True, max_depth=2, max_probes=2)
        self.assertEqual({x.reason for x in r.unresolved}, {"interior", "join", "separation"})
        self.assertTrue(r.witnesses)
        for w in r.witnesses:
            self.assertNotEqual(w.contact.first.uv, w.contact.second.uv)
            self.assertAlmostEqual(w.fraction, 0.5)

    def test_rotating_tangent_cones(self):
        s = square()
        p = plan_control_moves(
            s, {i: [-3 * y, 3 * x, 0] for i, (x, y, z) in s.control_points.items()}
        )
        self.assertFalse(p.check_collisions(include_neighbors=True).clear)
        self.assertTrue(p.check_collisions(include_neighbors=True, time_depth=4).clear)
        q = plan_control_moves(
            s, {i: [-3 * x, -3 * y, 0] for i, (x, y, z) in s.control_points.items()}
        )
        r = q.check_collisions(include_neighbors=True, time_depth=4)
        self.assertTrue(any(w.interval[0] <= 0.25 <= w.interval[1] for w in r.unresolved))

    def test_skew_swept_fan(self):
        from mesh_surf._adjacency import _separated
        from mesh_surf._bounds import Bounds

        a = np.deg2rad([0, 90, 210])
        rays = np.column_stack([np.cos(a), np.sin(a), np.full(3, 0.2)])
        self.assertTrue(_separated([Bounds(rays - 0.01, rays + 0.01)]))
        self.assertFalse(_separated([Bounds(rays - 0.21, rays + 0.21)]))

    def test_skip_unused_injectivity_work(self):
        from unittest.mock import patch

        s = mixed()
        p = plan_control_moves(s, {0: [0, 0, 0.01]}, relative=True)
        with patch("mesh_surf._adjacency._separated", side_effect=AssertionError):
            p.check_collisions()

    def test_batched_projections(self):
        from mesh_surf._spatial import roots
        from mesh_surf._sweep_time import _project

        s = mixed()
        p = next(roots(s))
        axes = np.random.default_rng(302).normal(size=(3, 30))
        batch = _project(p, p.lower, np.maximum(axes, 0), np.minimum(axes, 0))
        expected = np.asarray([p.projection(d, p.lower) for d in axes.T]).T
        np.testing.assert_allclose(batch, expected, atol=1e-14)

    def test_distant_obstacles_skip_extraction(self):
        from unittest.mock import patch

        s = mixed()
        p = plan_control_moves(s, {0: [0, 0, 1]}, relative=True)
        b = square()
        translate(b, 10).apply()
        q = translate(b, -2)
        with patch("mesh_surf._collisions.sweeps", side_effect=AssertionError):
            self.assertTrue(p.check_pair(q).clear)
            self.assertTrue(p.check_collisions(against=b).clear)
        self.assertFalse(p.check_collisions(against=b, tolerance=20).clear)
        p.apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            p.check_pair(q)

    def test_reuse_obstacle_tree(self):
        from unittest.mock import patch

        from mesh_surf import CollisionIndex

        s = square()
        translate(s, 1).apply()
        index = CollisionIndex(s)
        p = translate(square(), 2)
        direct = p.check_collisions(against=s, max_depth=1)
        with patch("mesh_surf._collisions.roots", side_effect=AssertionError):
            for _ in range(2):
                self.assertEqual(direct, p.check_collisions(against=index, max_depth=1))
        translate(s, 1).apply()
        self.assertTrue(index.stale)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.check_collisions(against=index)

    def test_local_obstacle_only_extracts_incident_panel_cell(self):
        from mesh_surf import SplinePanel
        from mesh_surf._sweep import sweeps

        x, y = np.mgrid[:12, :12]
        s = SplinePanel(np.stack([x, y, 0 * x], axis=2), degree=2)
        p = plan_control_moves(s, {0: [0, 0, 0.1]}, relative=True)
        r = p.check_collisions(against=square(), affected_only=True)
        self.assertFalse(r.clear)
        self.assertEqual(len(s._cells), 1)
        parts = list(sweeps(p, s._origin))
        self.assertEqual(sum(a.start is a.end for a in parts), 99)

    def test_mesh_stationary_sectors(self):
        from mesh_surf._sweep import sweeps

        s = mixed()
        h = s.insert_segment(4, "u", 0.47).created[0]
        p = plan_control_moves(s, {h: [0, 0, 0.03]}, relative=True)
        active = list(sweeps(p, s._origin, moving_only=True))
        self.assertEqual({a.source.chart for a in active}, {4})
        all_parts = list(sweeps(p, s._origin))
        self.assertEqual(sum(a.start is not a.end for a in all_parts), len(active))
        self.assertGreater(len(all_parts), len(active))

    def test_index_specific_charts(self):
        from mesh_surf import CollisionIndex

        obstacle = plates()._owner
        p = translate(square(), 0.25)
        first = CollisionIndex(obstacle, charts=[0, 0])
        second = CollisionIndex(obstacle, charts=[1])
        self.assertFalse(p.check_collisions(against=first).clear)
        r = p.check_collisions(against=second)
        self.assertEqual(r.obstacle_charts, (1,))
        self.assertTrue(r.clear)
        with self.assertRaises(ValueError):
            CollisionIndex(obstacle, charts=[])
        with self.assertRaises(TypeError):
            CollisionIndex(square(), charts=[0])

    def test_replacing_results_drops_binding(self):
        from dataclasses import replace

        p = plates()
        r = replace(p.check_collisions(), unresolved=())
        self.assertTrue(r.clear)
        with self.assertRaises(ValueError):
            p.apply(collision_guard=r)
        folded = plan_control_moves(square(), {3: [-2, 0, 0]}, relative=True)
        guard = replace(folded.check_motion(), angle_upper=0, area_lower=1)
        with self.assertRaises(ValueError):
            folded.apply(guard=guard)
        self.assertFalse(p.stale or folded.stale)

    def test_diagonal_box_clearance(self):
        a, b = square(), square()
        plan_control_moves(b, {i: [1.08, 1.08, 0] for i in range(4)}, relative=True).apply()
        p = translate(a, 0.03)
        self.assertTrue(p.check_collisions(against=b, tolerance=0.10).clear)
        self.assertFalse(p.check_collisions(against=b, tolerance=0.12).clear)

    def test_glancing_corner_clearance(self):
        a, b = square(), square()
        plan_control_moves(b, {i: [1.16, 1.0, 0] for i in range(4)}, relative=True).apply()
        p = plan_control_moves(a, {i: [0.16, -0.16, 0] for i in range(4)}, relative=True)
        r = p.check_collisions(against=b, tolerance=0.1)
        self.assertTrue(r.clear)
        self.assertEqual(r.pairs_checked, 1)
        r = p.check_collisions(against=b, tolerance=0.12, max_probes=1)
        self.assertTrue(r.witnesses)

    def test_nearest_sample_is_not_a_contact(self):
        from mesh_surf._collision_witness import closest
        from mesh_surf._sweep import sweeps

        a, b = square(), square()
        translate(b, 2).apply()
        (x,) = sweeps(translate(a, 0.5), a._origin)
        (y,) = sweeps(translate(b, -0.5), a._origin)
        best = closest(x, y)
        self.assertAlmostEqual(best.contact.distance, 1.0)
        self.assertAlmostEqual(best.fraction, 1.0)
        self.assertFalse(
            translate(a, 0.5).check_pair(translate(b, -0.5), tolerance=0.9, max_probes=1).witnesses
        )

    def test_clearance(self):
        a, b = square(), square()
        translate(b, 2).apply()
        p = translate(a, 0.5)
        for other, expected in [(b, 1.5), (translate(b, -0.5), 1.0), (translate(b, -3), 0.0)]:
            r = p.clearance(other)
            self.assertLessEqual(r.lower, expected)
            self.assertAlmostEqual(r.upper, expected)
            self.assertAlmostEqual(r.gap, 0.0)
            self.assertEqual(r.witness.contact.distance, r.upper)
        limited = p.clearance(b, max_pairs=0)
        self.assertTrue(limited.truncated)
        self.assertEqual(limited.upper, np.inf)
        self.assertIsNone(limited.witness)
        with self.assertRaises(ValueError):
            p.clearance(a)

    def test_refine_clearance(self):
        from mesh_surf import SplinePanel

        a = SplinePanel([[[x, y, x] for y in (0, 1)] for x in (0, 1)], degree=1)
        b = SplinePanel([[[x, y, x + 0.8] for y in (0, 1)] for x in (0, 1)], degree=1)
        p = translate(a, 0.1)
        coarse = p.clearance(b)
        fine = p.clearance(b, max_depth=2)
        self.assertTrue(coarse.converged)
        self.assertGreaterEqual(fine.lower, coarse.lower)
        self.assertLessEqual(fine.lower, 0.7 / np.sqrt(2))
        self.assertAlmostEqual(fine.upper, 0.7 / np.sqrt(2))
        self.assertTrue(p.clearance(b, max_gap=1).converged)
        with self.assertRaises(ValueError):
            p.clearance(b, max_gap=-1)

    def test_synchronized_clearance(self):
        from mesh_surf._sweep_time import _minimum_gap

        a, b = square(), square()
        translate(b, 1).apply()
        r = translate(a, 10).clearance(translate(b, 10))
        self.assertTrue(r.converged)
        self.assertAlmostEqual(r.lower, 1)
        self.assertAlmostEqual(_minimum_gap([(1.0, 0.0), (0.0, 1.0)]), 0.5)
        self.assertEqual(_minimum_gap([(-1.0, 0.0), (0.0, -1.0)]), 0)

    def test_curved_clearance_refinement(self):
        from mesh_surf import SplinePanel

        a = SplinePanel(
            [[[i * 0.5, j, z] for j in range(2)] for i, z in enumerate((1.0, -1.0, 1.0))],
            degree=(2, 1),
        )
        plane = square()
        translate(plane, -0.25).apply()
        p = translate(a, 0.1)
        coarse = p.clearance(plane)
        refined = p.clearance(plane, max_depth=2)
        self.assertGreater(refined.lower, coarse.lower)
        self.assertAlmostEqual(refined.lower, 0.25)
        self.assertAlmostEqual(refined.upper, 0.25)

    def test_indexed_clearance(self):
        from mesh_surf import CollisionIndex

        fixture = plates()._owner
        index = CollisionIndex(fixture, charts=[1])
        p = translate(square(), 0.125)
        self.assertAlmostEqual(p.clearance(fixture).upper, 0.0)
        r = p.clearance(index, max_depth=1)
        self.assertEqual(r.obstacle_charts, (1,))
        self.assertAlmostEqual(r.lower, 0.875)
        self.assertAlmostEqual(r.upper, 0.875)
        translate(fixture, 0.1).apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            p.clearance(index)

    def test_nonlocal_self_clearance(self):
        p = plates(0.33)
        r = p.clearance()
        self.assertTrue(r.self_query and r.converged)
        self.assertAlmostEqual(r.lower, 0.67)
        self.assertAlmostEqual(r.upper, 0.67)
        self.assertAlmostEqual(plates(2).clearance().upper, 0.0)
        empty = translate(square(), 1.0).clearance()
        self.assertTrue(empty.empty)
        self.assertEqual(empty.gap, 0.0)
        self.assertIsNone(empty.witness)

    def test_large_common_travel_retains_midpoint_gap(self):
        from mesh_surf._collision_witness import closest
        from mesh_surf._sweep import sweeps

        a, b = square(), square()
        translate(b, 1).apply()
        (x,) = sweeps(translate(a, 2.0**54), a._origin)
        (y,) = sweeps(translate(b, 2.0**54), a._origin)
        # The rounded controls coincide only at the endpoint.
        sample = closest(x, y, (0.5, 0.5))
        self.assertEqual(sample.contact.distance, 0.5)
        self.assertEqual(closest(x, y).fraction, 1.0)

    def test_consistent_distance_validation(self):
        p = plates()
        for x in [None, 1j, np.array([0.1]), float("inf"), 10**400]:
            with self.assertRaisesRegex(ValueError, "tolerance"):
                p.check_collisions(tolerance=x)
            with self.assertRaisesRegex(ValueError, "max_gap"):
                p.clearance(max_gap=x)

    def test_fail_closed_on_overflow(self):
        from mesh_surf import SplinePanel

        def plane(z):
            return SplinePanel([[[i, j, z] for j in range(2)] for i in range(2)], degree=1)

        p = translate(plane(1e308), 0.0)
        with np.errstate(all="ignore"):
            with self.assertRaisesRegex(ValueError, "range"):
                p.check_collisions(against=plane(-1e308))
            with self.assertRaisesRegex(ValueError, "range"):
                p.clearance(plane(-1e308))
            self.assertEqual(np.geterr()["over"], "ignore")
        self.assertFalse(p.stale)

    def test_release_bounds_after_time_hits_zero(self):
        a, b = square(), square()
        plan_control_moves(b, {i: [0.2, 0.3, 1.5] for i in range(4)}, relative=True).apply()
        p = translate(a, 0.0)
        q = plan_control_moves(b, {i: [-2, -1.3, 2.1] for i in range(4)}, relative=True)
        r = p.clearance(q)
        self.assertAlmostEqual(r.upper, 1.5)
        self.assertAlmostEqual(r.witness.fraction, 0.0)

    def test_witness_support(self):
        a, b = square(), square()
        plan_control_moves(b, {i: [1.3, 1.4, 0.4] for i in range(4)}, relative=True).apply()
        p = translate(a, -1.0)
        r = p.clearance(b)
        self.assertTrue(r.converged)
        self.assertAlmostEqual(r.lower, np.sqrt(0.41))
        np.testing.assert_allclose(r.witness.separation, [0.3, 0.4, 0.4], atol=1e-12)

    def test_combined_limit(self):
        a, b = square(), square()
        translate(b, 1).apply()
        p = plan_control_moves(
            a, {i: [-2 * x, 0, 2] for i, (x, y, z) in a.control_points.items()}, relative=True
        )
        limited = p.limit_collisions(against=b, motion_limits={"min_area_ratio": 0.5}, steps=8)
        self.assertTrue(limited.clear)
        self.assertLess(limited.fraction, 0.25)
        self.assertGreater(limited.fraction, 0.24)
        self.assertTrue(limited.motion.covers(limited.move))
        limited.apply()
        self.assertTrue(p.stale)

    def test_combined_paired_limit(self):
        a, b = square(), square()
        translate(b, 2).apply()
        p = translate(a, 0.5)
        q = plan_control_moves(
            b, {i: [-2 * x, 0, -0.5] for i, (x, y, z) in b.control_points.items()}, relative=True
        )
        combined = p.limit_pair(
            q, first_motion_limits={}, second_motion_limits={"min_area_ratio": 0.5}
        )
        self.assertTrue(combined.clear)
        self.assertTrue(combined.motion.covers(combined.move))
        self.assertTrue(combined.partner_motion.covers(combined.partner))
        self.assertEqual(combined.fraction, 63 / 256)
        self.assertEqual(combined.rejected_fraction, 0.25)
        with self.assertRaisesRegex(ValueError, "already supplied"):
            combined.apply(second_limits={"guard": None})
        with self.assertRaises(RefinementError):
            combined.apply(first_limits={"max_motion": 0.01})
        self.assertFalse(p.stale or q.stale)
        combined.apply()
        self.assertTrue(p.stale and q.stale)

    def test_combined_search_keeps_owners_separate(self):
        from unittest.mock import patch

        from mesh_surf._cell_bounds import native_cells

        a, b = square(), square()
        translate(b, 2).apply()
        p = translate(a, 0.5)
        q = plan_control_moves(
            b, {i: [-2 * x, 0, -0.5] for i, (x, y, z) in b.control_points.items()}, relative=True
        )
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as calls:
            r = p.limit_pair(
                q, steps=5, first_motion_limits={}, second_motion_limits={"min_area_ratio": 0.5}
            )
        for source in (a, b):
            self.assertEqual(sum(c.args[0] is source for c in calls.call_args_list), 1)
        self.assertEqual(r.motion, r.move.check_motion())
        self.assertEqual(r.partner_motion, r.partner.check_motion(min_area_ratio=0.5))
        # Only the zero trial has no affected windows on these two single-cell panels.
        self.assertEqual(r.boxes_checked, 2 * (r.trials - 1))
        self.assertEqual(p.limit_pair(q).boxes_checked, 0)
        single = q.limit_collisions(against=a, steps=5, motion_limits={"min_area_ratio": 0.5})
        self.assertEqual(single.boxes_checked, single.trials - 1)

    def test_combined_motion_budget(self):
        a, b = square(), square()
        translate(b, 2).apply()
        p, q = translate(a, 0.1), translate(b, -0.1)
        for budget in (1, 2):
            r = p.limit_pair(q, first_motion_limits={}, second_motion_limits={}, total_boxes=budget)
            self.assertTrue(r.clear)
            self.assertEqual(r.boxes_checked, budget)
            self.assertEqual(r.budget_exhausted, budget == 1)
            self.assertEqual(r.fraction, float(budget == 2))
            self.assertTrue(r.partner_motion.covers(r.partner))
        with self.assertRaises(ValueError):
            p.limit_collisions(total_boxes=2)
        with self.assertRaises(ValueError):
            p.limit_collisions(total_boxes=0, motion_limits={})
