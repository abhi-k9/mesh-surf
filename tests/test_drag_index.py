"""Revision-safe reuse in local cage and panel previews."""

import unittest

from mesh_surf import CollisionIndex, SplinePanel, plan_control_moves

if __package__:
    from .test_nested import nested
else:
    from test_nested import nested


def grid(n=6):
    return SplinePanel([[[i, j, 0] for j in range(n)] for i in range(n)], degree=1)


def drag(s, h=0, dz=0.1):
    return plan_control_moves(s, {h: [0, 0, dz]}, relative=True)


class DragIndexTests(unittest.TestCase):
    def test_snapshot_coverage(self):
        s = nested()
        self.assertFalse(CollisionIndex(s, charts=[4]).covers(s))
        self.assertTrue(CollisionIndex(s, charts=reversed(range(7))).covers(s))
        c = CollisionIndex(s)
        self.assertTrue(c.covers(s))
        self.assertFalse(c.covers(nested()))
        drag(s).apply()
        self.assertFalse(c.covers(s))

    def test_dormant_profile_siblings(self):
        from mesh_surf._sweep import sweeps

        s = nested(1)
        h = s.insert_face_point(1)
        m = drag(s, h)
        selected = list(sweeps(m, s._origin, local=True))
        self.assertTrue(any(p.start is p.end for p in selected))
        self.assertEqual({p.source.chart for p in selected}, {4, 5, 6})
        self.assertEqual(sum(p.start is not p.end for p in selected), 3)

    def test_local_self(self):
        for s, ids in [(grid(), (0, 7)), (nested(), (5, 6))]:
            c = CollisionIndex(s)
            for h in ids:
                m = drag(s, h, 1e-7)
                for flag in (True, False):
                    opts = {"affected_only": True, "include_neighbors": flag, "tolerance": 1e-12}
                    a = m.check_collisions(**opts)
                    b = m.check_collisions(self_index=c, **opts)
                    self.assertEqual(a.clear, b.clear)
                    self.assertEqual(a.pairs_checked, b.pairs_checked)
                    self.assertTrue(b.covers(m))

    def test_wrong_scope(self):
        s = nested()
        m = drag(s)
        c = CollisionIndex(s)
        for opts in (
            {"self_index": c},
            {"self_index": c, "affected_only": True, "against": grid()},
            {"self_index": CollisionIndex(s, charts=[4]), "affected_only": True},
            {"self_index": CollisionIndex(nested()), "affected_only": True},
        ):
            with self.assertRaises(ValueError):
                m.check_collisions(**opts)
        with self.assertRaises(TypeError):
            m.check_collisions(affected_only=True, self_index=s)
        s.insert_face_point(1)
        with self.assertRaisesRegex(ValueError, "stale"):
            drag(s).check_collisions(affected_only=True, self_index=c)

    def test_empty_drag(self):
        from unittest.mock import patch

        s = nested()
        c = CollisionIndex(s)
        with patch("mesh_surf._collisions.sweeps", side_effect=AssertionError):
            for index in (None, c):
                m = drag(s, dz=0)
                r = m.check_collisions(affected_only=True, self_index=index, max_pairs=0)
                self.assertTrue(r.clear and r.covers(m))
                self.assertEqual(r.pairs_checked, 0)

    def test_index_size(self):
        self.assertEqual(CollisionIndex(grid()).cell_count, 25)
        s = nested()
        self.assertEqual(
            CollisionIndex(s).cell_count,
            sum(CollisionIndex(s, charts=[f]).cell_count for f in range(7)),
        )

    def test_panel_start_reuse(self):
        from unittest.mock import patch

        from mesh_surf._spatial import roots

        s = grid(12)
        index = CollisionIndex(s)
        with patch("mesh_surf._sweep.roots", wraps=roots) as extract:
            for h in (0, 7, 11):
                drag(s, h).check_collisions(affected_only=True, self_index=index)
        self.assertEqual(extract.call_count, 3)
        self.assertTrue(all(c.args[0] is not s for c in extract.call_args_list))

    def test_lr_start_reuse(self):
        from unittest.mock import patch

        from mesh_surf._spatial import roots

        s = nested(1)
        h = s.insert_segment(4, "u", 0.4).created[0]
        c = CollisionIndex(s)
        m = drag(s, h)
        opts = {"affected_only": True, "include_neighbors": True}
        a = m.check_collisions(**opts)
        with patch("mesh_surf._sweep.roots", wraps=roots) as calls:
            b = m.check_collisions(**opts, self_index=c)
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(a.pairs_checked, b.pairs_checked)
        self.assertEqual(a.clear, b.clear)

    def test_indexed_crossing(self):
        if __package__:
            from .test_sweep import plates
        else:
            from test_sweep import plates
        m = plates()
        c = CollisionIndex(m._owner)
        opts = {"affected_only": True, "self_index": c}
        r = m.check_collisions(**opts, max_probes=2)
        self.assertFalse(r.clear)
        self.assertTrue(r.witnesses)
        self.assertAlmostEqual(r.earliest_witness.fraction, 0.5)
        limited = m.limit_collisions(**opts, steps=6, tolerance=0.02)
        self.assertTrue(limited.clear)
        self.assertTrue(0.47 < limited.fraction < 0.49)
        limited.apply()
        self.assertTrue(c.stale)

    def test_single_support(self):
        from unittest.mock import patch

        s = nested()
        c = CollisionIndex(s)
        m = drag(s, 6)
        with patch.object(type(m), "affected_windows", wraps=m.affected_windows) as calls:
            m.check_collisions(affected_only=True, self_index=c)
        self.assertEqual(calls.call_count, 1)

    def test_nested_start_reuse(self):
        from unittest.mock import patch

        from mesh_surf._spatial import roots

        s = nested(4)
        with patch("mesh_surf._sweep.roots", wraps=roots) as calls:
            drag(s, 8, 1e-7).check_collisions(affected_only=True, self_index=CollisionIndex(s))
        self.assertEqual(calls.call_count, 1)
        h = s.insert_face_point(1)
        m = drag(s, h)
        with patch("mesh_surf._sweep.roots", wraps=roots) as calls:
            m.check_collisions(affected_only=True, self_index=CollisionIndex(s))
        self.assertEqual(calls.call_count, 2)

    def test_lazy_self_search(self):
        from unittest.mock import patch

        if __package__:
            from .test_sweep import plates
        else:
            from test_sweep import plates
        with patch("mesh_surf._collision_limit.CollisionIndex", wraps=CollisionIndex) as calls:
            self.assertTrue(plates(0.1).limit_collisions(affected_only=True).clear)
            self.assertEqual(calls.call_count, 0)
            report = plates().limit_collisions(steps=6, affected_only=True)
            self.assertTrue(report.clear)
            self.assertEqual(calls.call_count, 1)

    def test_shared_frame(self):
        from mesh_surf._spatial import common_frame

        s = grid(2)
        t = SplinePanel([[[i, j, 1] for j in range(2)] for i in range(2)], degree=1)
        m = drag(s, 0, 2)
        index = CollisionIndex._fixture(t, common_frame(s, t))
        self.assertEqual(m.check_collisions(against=t), m.check_collisions(against=index))

    def test_fixture_search(self):
        from unittest.mock import patch

        s = grid(2)
        t = SplinePanel([[[i, j, 1] for j in range(2)] for i in range(2)], degree=1)
        m = plan_control_moves(s, {i: [0, 0, 2] for i in s.control_points}, relative=True)
        with patch.object(CollisionIndex, "_fixture", wraps=CollisionIndex._fixture) as builds:
            result = m.limit_collisions(against=t)
        self.assertEqual(builds.call_count, 1)
        self.assertTrue(result.clear)
        self.assertLess(result.fraction, 0.5)
        self.assertGreater(result.fraction, 0.49)
        drag(t).apply()
        self.assertFalse(result.check.covers(result.move))

    def test_avoid_unused_index(self):
        from unittest.mock import patch

        if __package__:
            from .test_sweep import plates
        else:
            from test_sweep import plates
        m = plates()
        with patch("mesh_surf._collision_limit.CollisionIndex", side_effect=AssertionError):
            self.assertTrue(m.limit_collisions(affected_only=True, total_pairs=0).budget_exhausted)
            self.assertEqual(m.limit_collisions(affected_only=True, steps=0).fraction, 0)

    def test_hull_exclusion_without_preview(self):
        from unittest.mock import patch

        s = grid()
        other = SplinePanel([[[i, j, 10] for j in range(2)] for i in range(2)], degree=1)
        with patch("mesh_surf._collisions.preview", side_effect=AssertionError):
            self.assertTrue(drag(s).check_collisions(against=other).clear)
            self.assertTrue(drag(s, dz=0).check_pair(drag(other)).clear)

    def test_extrema_invalidation(self):
        from mesh_surf._motion import preview
        from mesh_surf._spatial import cage_bounds

        for s in (grid(), nested()):
            first = cage_bounds(s)
            cache = s._control_extrema
            self.assertTrue((cage_bounds(s).hi == first.hi).all())
            self.assertIs(s._control_extrema, cache)
            m = drag(s, dz=10)
            second = cage_bounds(preview(m))
            self.assertGreater(second.hi[2], first.hi[2])
            self.assertTrue((cage_bounds(s).hi == first.hi).all())
            m.apply()
            self.assertTrue((cage_bounds(s).hi == second.hi).all())

    def test_no_fixture_partition(self):
        from unittest.mock import patch

        s = grid()
        with patch("mesh_surf._collisions._partition", side_effect=AssertionError):
            self.assertFalse(drag(s).check_collisions(against=grid(), affected_only=True).clear)

    def test_translated_fixture(self):
        def sheet(z):
            return SplinePanel(
                [[[i, j, 2.0**40 + z] for j in range(2)] for i in range(2)], degree=1
            )

        s, t = sheet(0), sheet(1)
        m = plan_control_moves(s, {i: [0, 0, 2] for i in s.control_points}, relative=True)
        a = m.limit_collisions(against=t)
        b = m.limit_collisions(against=CollisionIndex(t))
        self.assertEqual(a.fraction, b.fraction)
        self.assertTrue(0.49 < b.fraction < 0.5)

    def test_stale_clearance_partner(self):
        s, t = grid(), grid()
        p = drag(t)
        drag(t).apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            drag(s).clearance(p, max_pairs=0)

    def test_selected_fixture_clearance(self):
        s = grid()
        t = SplinePanel([[[i + 4, j + 4, 1] for j in range(2)] for i in range(2)], degree=1)
        m = drag(s)
        a = m.clearance(t)
        b = m.clearance(CollisionIndex(t), affected_only=True)
        self.assertLess(a.upper, b.lower)
        self.assertTrue(b.affected_only)
        self.assertTrue(drag(s, dz=0).clearance(t, affected_only=True).empty)

    def test_local_self_clearance(self):
        s = grid()
        m = drag(s)
        r = m.clearance(affected_only=True)
        self.assertTrue(r.self_query and r.affected_only)
        self.assertAlmostEqual(r.lower, 1)
        self.assertAlmostEqual(r.upper, 1)
        self.assertTrue(drag(grid(2)).clearance(affected_only=True).empty)

    def test_cached_clearance(self):
        s = grid()
        m = drag(s)
        a = m.clearance(affected_only=True)
        b = m.clearance(affected_only=True, self_index=CollisionIndex(s))
        self.assertEqual((a.lower, a.upper), (b.lower, b.upper))
        self.assertTrue(b.converged)
        with self.assertRaises(ValueError):
            m.clearance(self_index=CollisionIndex(s))

    def test_clearance_threshold(self):
        m = drag(grid())
        r = m.clearance(affected_only=True)
        self.assertTrue(r.above(0.5))
        self.assertFalse(r.above(r.lower))
        self.assertTrue(r.within(r.upper))
        self.assertFalse(r.within(0.5))
        for d in (-1, float("nan")):
            with self.assertRaises(ValueError):
                r.above(d)

    def test_cheap_distance_cutoff(self):
        from unittest.mock import patch

        from mesh_surf._sweep import sweeps
        from mesh_surf._sweep_time import path_distance

        s = grid()
        cells = list(sweeps(drag(s), s._origin))
        with patch("mesh_surf._sweep_time._supports", side_effect=AssertionError):
            self.assertGreater(path_distance(cells[0], cells[-1], cutoff=1), 1)

    def test_nested_clearance_overlay(self):
        s = nested(1)
        h = s.insert_face_point(1)
        c = CollisionIndex(s)
        m = drag(s, h, 1e-6)
        a = m.clearance(affected_only=True)
        b = m.clearance(affected_only=True, self_index=c)
        self.assertFalse(b.empty)
        self.assertAlmostEqual(a.lower, b.lower)
        self.assertAlmostEqual(a.upper, b.upper)
        empty = m.scaled(0).clearance(affected_only=True, self_index=c)
        self.assertTrue(empty.empty and empty.converged)
        self.assertFalse(empty.within(1))
        self.assertTrue(empty.above(1))

    def test_paired_scope_and_budget(self):
        s, t = grid(3), grid(3)
        m, p = drag(s), drag(t, 1)
        r = m.clearance(p, affected_only=True, max_pairs=0)
        self.assertTrue(r.truncated)
        self.assertFalse(r.above(0.1) or r.within(0.1))
        self.assertTrue(m.clearance(p, affected_only=True).within(0.01))
        with self.assertRaises(ValueError):
            m.clearance(t, affected_only=True, self_index=CollisionIndex(s))

    def test_full_coverage(self):
        from unittest.mock import patch

        from mesh_surf._intersect import _candidates

        s = grid(4)
        m = plan_control_moves(s, {i: [0, 0, 1] for i in s.control_points}, relative=True)
        c = CollisionIndex(s)
        with patch("mesh_surf._collisions._candidates", wraps=_candidates) as search:
            self.assertTrue(m.check_collisions(affected_only=True, self_index=c).clear)
            self.assertEqual(search.call_count, 1)
        self.assertEqual(m.clearance(affected_only=True, self_index=c).lower, m.clearance().lower)

    def test_lazy_details(self):
        from mesh_surf._motion import preview

        s = nested()
        for f in (0, 2, 3, 4):
            s.insert_segment(f, "u", 0.4)
        h = next(iter(s.chart_knots(4)))
        m = drag(s, h)
        p = preview(m)
        self.assertEqual(len(p._in_cell.cache), 0)
        m.point(4, 0.42, 0.42)
        self.assertEqual({f for f, _ in p._in_cell.cache}, {4})
        self.assertIsNot(p._chart_basis(4), s._chart_basis(4))
        self.assertTrue(any(d.lr is p._chart_basis(4) for d in p._in_cell[4, 0]))
        self.assertFalse(s._chart_basis(4)._nets)

    def test_extrema_ownership(self):
        from mesh_surf._motion import displacement, preview
        from mesh_surf._spatial import cage_bounds

        s = nested()
        cage_bounds(s)
        m = drag(s)
        for v in (preview(m), displacement(m)):
            self.assertIsNone(v._control_extrema)
            cage_bounds(v)
            self.assertIs(v._control_extrema[1], v._values)
        self.assertIs(s._control_extrema[1], s._values)

    def test_lr_multi_preview(self):
        import numpy as np

        s = nested()
        handles = [s.insert_segment(f, "v", 0.46).created[5] for f in (2, 4)]
        m = plan_control_moves(s, {i: [0.02, 0, 0.03] for i in handles}, relative=True)
        first = [s.point(f, 0.42, 0.48) for f in (2, 4)]
        end = [m.point(f, 0.42, 0.48) for f in (2, 4)]
        for f, a, b in zip((2, 4), first, end, strict=True):
            np.testing.assert_allclose(m.scaled(0.5).point(f, 0.42, 0.48), (a + b) / 2)
            np.testing.assert_allclose(m.offset(f, 0.42, 0.48), b - a, atol=1e-13)
            np.testing.assert_equal(s.point(f, 0.42, 0.48), a)
        m.apply()
        np.testing.assert_allclose([s.point(f, 0.42, 0.48) for f in (2, 4)], end)
