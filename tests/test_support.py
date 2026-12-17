"""Control support, motion windows and affected-only spatial checks."""

import unittest

from mesh_surf import plan_control_moves
from mesh_surf._lr import Cell
from mesh_surf._support import WindowIndex, overlaps

if __package__:
    from .test_g2 import fan
    from .test_nested import nested
    from .test_spline_mesh import cube
else:
    from test_g2 import fan
    from test_nested import nested
    from test_spline_mesh import cube


class SupportTests(unittest.TestCase):
    def test_overlapping_native_roots(self):
        s = nested()
        index = WindowIndex(s, [(4, Cell(0.75, 0.9375, 0.625, 0.875))])
        for box in [Cell(0.5, 1, 0.5, 1), Cell(0.875, 1, 0.75, 1), Cell(0.8, 0.875, 0.75, 0.8125)]:
            self.assertTrue(index.touches(4, box))
            self.assertFalse(index.touches(5, box))
        self.assertFalse(index.touches(4, Cell(0.5, 0.75, 0.5, 1)))
        self.assertFalse(index.touches(4, Cell(0.875, 1, 0.875, 1)))

    def test_compact_support_of_innermost_handle(self):
        for n in (1, 2, 5, 8):
            s = nested(n)
            h = 4 + n
            m = plan_control_moves(s, {h: [0, 0, 1e-5 * 16 ** (1 - n)]}, relative=True)
            start = 1 - 4.0**-n
            self.assertEqual(
                m.affected_windows(), tuple((f, Cell(start, 1, start, 1)) for f in (4, 5, 6))
            )
            check = m.check_motion(
                allow_poles=True,
                split_profiles=True,
                max_boxes=48,
                max_angle=0.05,
                min_area_ratio=0.95,
            )
            self.assertTrue(check.clear)
            self.assertEqual(check.boxes_checked, 48)
            self.assertFalse(m.check_motion(split_profiles=True).clear)
            self.assertEqual(s.basis(4, start, 1).get(h, 0), 0)
            self.assertGreater(s.basis(4, (1 + start) / 2, 1)[h], 0)

    def test_donor_covers_all_detail_sectors(self):
        s = nested()

        def move(keys):
            return plan_control_moves(s, {k: [0, 0, 0.001] for k in keys}, relative=True)

        self.assertEqual(move([1, 6]).affected_windows(), move([1]).affected_windows())

    def test_older_control_excludes_replaced_core(self):
        s = nested(4)
        for handles, n in [((5,), 2), ((5, 6), 2), ((5, 7), 2), ((5, 8), 3), ((5, 6, 7, 8), 1)]:
            m = plan_control_moves(s, {h: [0, 0, 1e-6] for h in handles}, relative=True)
            boxes = [b for f, b in m.affected_windows() if f == 4]
            self.assertEqual(len(boxes), n)
            for i, box in enumerate(boxes):
                for other in boxes[:i]:
                    self.assertFalse(overlaps(box, other))
            for radius in [0.31, 0.2, 0.03, 0.007, 0.002, 0.0005, 0]:
                x = 1 - radius
                basis = s.basis(4, x, x)
                covered = any(a <= x <= b and c <= x <= d for a, b, c, d in boxes)
                self.assertEqual(covered, any(basis.get(h, 0) > 0 for h in handles))

    def test_strict_guard_distinguishes_bands_from_pole(self):
        s = nested(4)
        for handles in [(5,), (5, 6), (5, 7), (5, 8), (5, 6, 7, 8)]:
            m = plan_control_moves(s, {h: [0, 0, 1e-7] for h in handles}, relative=True)
            report = m.check_motion(split_profiles=True)
            self.assertEqual(report.clear, 8 not in handles)
            if 8 in handles:
                self.assertTrue(m.check_motion(split_profiles=True, allow_poles=True).clear)

    def test_mapped_detail_reaches_beyond_unwarped_square(self):
        for rule in ("regular", "g2"):
            s = cube(corner_rule=rule)
            outer = s.insert_vertex_point(0)
            h = s.insert_vertex_point(0)
            m = plan_control_moves(s, {h: [0, 0, 0.001]}, relative=True)
            for f, b in m.affected_windows():
                self.assertGreater(s.basis(f, 0.063, 0.063)[h], 0)
                self.assertEqual(b, Cell(0, 0.09375, 0, 0.09375))
            self.assertEqual(len(m.affected_windows()), 3)
            older = plan_control_moves(s, {outer: [0, 0, 0.001]}, relative=True)
            self.assertTrue(all(b.u0 > 0 or b.v0 > 0 for _, b in older.affected_windows()))

    def test_positive_shear_can_expand_the_opposite_side(self):
        s = fan(5)
        h = s.insert_edge_point(0, 1)
        m = plan_control_moves(s, {h: [0, 0, 0.001]}, relative=True)
        self.assertGreater(s.basis(0, 0.248, 0.06)[h], 0)
        self.assertIn((0, Cell(0.21875, 0.5, 0, 0.25)), m.affected_windows())

    def test_mapped_union_preserves_coverage_without_double_counting(self):
        s = cube(corner_rule="g2")
        a = s.insert_vertex_point(0)
        b = s.insert_edge_point(0, 1)
        ids = (a, b, *s.insert_segment(0, "u", 0.4).created)

        def windows(keys):
            m = plan_control_moves(s, {k: [0, 0, 0.01] for k in keys}, relative=True)
            return m.affected_windows()

        original = windows([a]) + windows([b]) + windows(ids[2:])
        union = windows(ids)
        self.assertEqual(union, windows(reversed(ids)))
        for i, (f, box) in enumerate(union):
            self.assertTrue(all(f != g or not overlaps(box, other) for g, other in union[:i]))
        for f in {f for f, _ in original}:

            def area(box):
                return (box.u1 - box.u0) * (box.v1 - box.v0)

            total = sum(area(box) for g, box in union if f == g)
            if f == 0:
                self.assertLess(total, sum(area(box) for g, box in original if f == g))
            for g, box in original:
                if f == g:
                    self.assertAlmostEqual(
                        area(box),
                        sum(
                            (min(box.u1, p.u1) - max(box.u0, p.u0))
                            * (min(box.v1, p.v1) - max(box.v0, p.v0))
                            for chart, p in union
                            if f == chart and overlaps(box, p)
                        ),
                    )

    def test_only_extract_native_roots_in_the_motion_support(self):
        from unittest.mock import patch

        from mesh_surf._mesh_bounds import mesh_pieces

        s = nested(8)
        m = plan_control_moves(s, {12: [0, 0, 1e-5 * 16**-7]}, relative=True)
        extracted = []

        def record(*args, **kwargs):
            result = mesh_pieces(*args, **kwargs)
            extracted.extend((args[1][0], c) for c in result[0])
            return result

        with patch("mesh_surf._spatial.mesh_pieces", side_effect=record):
            check = m.check_motion(allow_poles=True, split_profiles=True)
        self.assertTrue(check.clear)
        self.assertCountEqual(extracted, m.affected_windows() * 2)

    def test_swept_contact_retains_stationary_geometry_and_detects_fixture(self):
        from mesh_surf import SplinePanel
        from mesh_surf._sweep import sweeps

        s = nested(4)
        m = plan_control_moves(s, {8: [0, 0, 0.2]}, relative=True)
        active = list(sweeps(m, s._origin, moving_only=True))
        all_parts = list(sweeps(m, s._origin))
        self.assertGreater(len(all_parts), len(active))
        self.assertCountEqual([(p.source.chart, p.cell) for p in active], m.affected_windows())
        self.assertCountEqual(
            [(p.source.chart, p.cell) for p in all_parts if p.start is not p.end],
            m.affected_windows(),
        )
        site = (4, 1, 1)
        a = s.point(*site)
        p = a + 0.5 * m.offset_at(*site)
        self.assertGreater(p[2], a[2])
        fixture = SplinePanel(
            [[p + [x, y, 0] for x in (-0.01, 0.01)] for y in (-0.01, 0.01)], degree=(1, 1)
        )
        self.assertFalse(m.check_collisions(against=fixture, affected_only=True).clear)

    def test_control_window_snapshot_and_retirement(self):
        from mesh_surf import MoveWindow

        s = nested(1)
        old = s.control_windows(5)
        self.assertEqual(len(old), 3)
        s.insert_face_point(1)
        self.assertEqual(len(s.control_windows(5)), 6)
        self.assertEqual(len(old), 3)
        for h in (1, 5, 6):
            move = plan_control_moves(s, {h: [0, 0, 0.03]}, relative=True)
            self.assertEqual(s.control_windows(h), move.affected_windows())
            self.assertTrue(all(isinstance(w, MoveWindow) for w in s.control_windows(h)))
        s = cube()
        h = s.insert_face_point(0)
        new = s.insert_segment(0, "u", 0.4)
        with self.assertRaisesRegex(ValueError, "retired"):
            s.control_windows(h)
        control = new.created[0]
        move = plan_control_moves(s, {control: [0, 0, 0.03]}, relative=True)
        self.assertEqual(s.control_windows(control), move.affected_windows())

    def test_panel_control_windows_follow_native_knots(self):
        from mesh_surf import SplinePanel

        s = SplinePanel([[[x, y, 0] for y in range(4)] for x in range(5)], degree=2)
        for i in s.control_points:
            move = plan_control_moves(s, {i: [0, 0, 0.03]}, relative=True)
            self.assertEqual(s.control_windows(i), move.affected_windows())
            self.assertTrue(all(w.chart is None for w in s.control_windows(i)))
        with self.assertRaises(ValueError):
            s.control_windows(10000)

    def test_position_bound_skips_unaffected_roots(self):
        from unittest.mock import patch

        import numpy as np

        from mesh_surf._motion import displacement
        from mesh_surf._spatial import roots

        s = nested(8)
        m = plan_control_moves(s, {12: [0, 0, 0.1]}, relative=True)
        previous = list(roots(displacement(m), s.control_charts(12)))

        def radius(p):
            return np.hypot.reduce(np.maximum(abs(p.lo), abs(p.hi)), axis=1).max()

        reference = max(map(radius, previous))
        visited = []

        def record(*args, **kwargs):
            for p in roots(*args, **kwargs):
                visited.append((p.source.chart, p.cell))
                yield p

        with patch("mesh_surf._move.roots", side_effect=record):
            bound = m.position_bound()
        self.assertAlmostEqual(bound, reference, places=14)
        self.assertLess(len(visited), len(previous))
        self.assertCountEqual(visited, m.affected_windows())
        self.assertGreaterEqual(bound, np.linalg.norm(m.offset_at(4, 1, 1)))
        self.assertLess(bound, m.deviation_bound)
        m.apply(max_deviation=bound)

    def test_travel_encloses_overlapping_weighted_controls(self):
        import numpy as np

        s = cube(corner_rule="g2")
        vertex = s.insert_vertex_point(0)
        edge = s.insert_edge_point(0, 1)
        inner = s.insert_vertex_point(0)
        s.set_weight(vertex, 1.8)
        s.set_weight(edge, 0.5)
        u, v = np.mgrid[0:1:39j, 0:1:39j]
        for ids in [(vertex, edge), (edge, inner), (0, vertex, edge, inner)]:
            m = plan_control_moves(
                s, {h: [0.02, i * 0.01, (-1) ** i * 0.1] for i, h in enumerate(ids)}, relative=True
            )
            bound = m.position_bound()
            self.assertLessEqual(bound, m.deviation_bound)
            for f in {w.chart for w in m.affected_windows()}:
                delta = m.offset_derivatives(f, u, v).point
                self.assertLessEqual(np.linalg.norm(delta, axis=-1).max(), bound + 1e-14)
