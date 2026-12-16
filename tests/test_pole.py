"""Rational derivative hulls and injectivity at extraordinary vertices."""

import unittest

import numpy as np

from mesh_surf import SplineMesh, plan_control_moves
from mesh_surf._bezier import bernstein
from mesh_surf._pole import tangent_net


def cage(rule="cubic"):
    return SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
        corner_rule=rule,
    )


def shift(s, delta=(0, 0, 0.001)):
    return plan_control_moves(s, {i: delta for i in s.control_points}, relative=True)


class PoleTests(unittest.TestCase):
    def test_product_partial(self):
        rng = np.random.default_rng(251)
        u, v = rng.random((2, 25))

        def evaluate(h):
            return np.einsum(
                "ni,nj,ijk->nk", bernstein(u, h.shape[0] - 1), bernstein(v, h.shape[1] - 1), h
            )

        for p, q in [(1, 1), (2, 4), (3, 3), (5, 3)]:
            h = rng.normal(size=(p + 1, q + 1, 4))
            h[..., 3] = rng.uniform(0.1, 2.0, size=(p + 1, q + 1))
            a = evaluate(h)
            for axis, d in enumerate((p, q)):
                b = evaluate(d * np.diff(h, axis=axis))
                expected = b[:, :3] * a[:, 3:] - a[:, :3] * b[:, 3:]
                np.testing.assert_allclose(evaluate(tangent_net(h, axis)), expected, atol=1e-13)

    def test_structural_zeros(self):
        from mesh_surf._pole import generators
        from mesh_surf._spatial import roots

        h = list(roots(cage()))[18].nets[0, 0]
        for axis in range(2):
            lo, hi = generators(h, axis)
            self.assertEqual(len(lo), 33)
            self.assertTrue((hi >= lo).all())
        damaged = h.copy()
        damaged[:, 0] = damaged[0, 0]
        self.assertIsNone(generators(damaged, 0))
        tiny = h.copy()
        tiny[-2, -1, 1] += 1.0e-15
        self.assertIsNone(generators(tiny, 0))

    def test_static_chords(self):
        from mesh_surf._adjacency import shared_boundary
        from mesh_surf._spatial import roots

        p = list(roots(cage()))[18]
        self.assertTrue(shared_boundary(p, p))
        from mesh_surf import SplinePanel

        s = SplinePanel([[[i * j, j, 0] for j in (0, 1)] for i in (0, 1)], degree=1)
        p = next(roots(s))
        self.assertFalse(shared_boundary(p, p))

    def test_moving_pole_regression(self):
        for rule in ("cubic", "regular", "g2"):
            move = shift(cage(rule))
            report = move.check_collisions(
                include_neighbors=True, affected_only=True, max_depth=3, max_pairs=5000
            )
            self.assertTrue(report.clear, rule)
            move.apply(collision_guard=report)

    def test_collapsed_motion_not_excluded(self):
        s = cage()
        p = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        self.assertFalse(p.check_collisions(include_neighbors=True).clear)

    def test_radial_cone(self):
        from mesh_surf._pole import radial

        h = np.ones((4, 4, 4))
        h[..., :2] = np.moveaxis(np.mgrid[:4, :4], 0, -1)
        for u, v in ((0, 0), (1, 1), (1, 0), (0, 1)):
            c = radial(h, u, v)
            self.assertEqual(c.lo.shape, (15, 3))
            self.assertTrue(np.all((c.lo @ [1 - 2 * u, 1 - 2 * v, 0]) > 0))
        h[-1, -1] = h[0, 0]
        self.assertIsNone(radial(h, 0, 0))

    def test_trace_orientations(self):
        from mesh_surf import SplinePanel
        from mesh_surf._adjacency import _trace
        from mesh_surf._spatial import roots

        s = SplinePanel([[[x, y, 0] for y in range(2)] for x in range(2)], degree=1)
        p = next(roots(s))
        for k, d in enumerate(([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0])):
            rays = _trace(p, k)
            self.assertGreater((rays.lo @ d).min(), 0.99)

    def test_independent_scales(self):
        from mesh_surf._pole import generators, radial

        h = np.ones((3, 3, 4))
        h[..., :2] = np.moveaxis(np.mgrid[:3, :3], 0, -1)
        expected = generators(h, 0)
        for scale in [1e-280, 1e280]:
            data = h * [scale, scale, scale, 1 / scale]
            with np.errstate(over="raise"):
                np.testing.assert_allclose(generators(data, 0), expected)
                np.testing.assert_allclose(radial(data, 0, 0).lo, radial(h, 0, 0).lo)
        data = h.copy()
        data[1, 0] = data[0, 0]
        data[1, 0, 0] = -1e-300
        data[-1, -1, 2] = 1e300
        self.assertIsNone(generators(data, 0))

    def test_subinterval_spokes(self):
        s = cage()
        p = plan_control_moves(s, {i: [-y, x, z] for i, (x, y, z) in s.control_points.items()})
        self.assertFalse(p.check_collisions(include_neighbors=True).clear)
        r = p.check_collisions(include_neighbors=True, time_depth=2, max_depth=1)
        self.assertTrue(r.clear)
        collapsed = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        self.assertFalse(collapsed.check_collisions(include_neighbors=True, time_depth=2).clear)

    def test_constant_details(self):
        from mesh_surf._spatial import roots

        s = cage()
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.03])
        p = list(roots(s, [4]))[2]
        self.assertIsNone(p.polynomial)
        outside = p.children[0]
        self.assertIs(outside.polynomial, outside.nets[0, 0])
        cap = p.children[3].children[3].children[3]
        self.assertIsNotNone(cap.polynomial)
        a = cap.polynomial[-1, -1]
        np.testing.assert_allclose(a[:3] / a[3] + s._origin, s.point(4, 1, 1))

    def test_profile_rows(self):
        from mesh_surf._detail import _profile
        from mesh_surf._pole import profile_row

        for degree in (3, 5, 9):
            for sharp in (True, False):
                for a in (0.0, 0.25, 0.5, 0.75):
                    for reverse in (True, False):
                        u = np.linspace(0, 1, 11)
                        row = profile_row(a, a + 0.2, reverse, sharp, degree)
                        x = a + 0.2 * (1 - u if reverse else u)
                        np.testing.assert_allclose(
                            bernstein(u, degree) @ row, _profile(x, 1.0, 0, sharp)[0], atol=1e-14
                        )
        self.assertIsNone(profile_row(0.2, 0.4, False, False, 3))

    def test_normal_product(self):
        from mesh_surf._pole_normals import normal_net
        from mesh_surf._spatial import roots

        s = cage()
        p = list(roots(s))[18]
        h = p.nets[0, 0]
        n = normal_net(h)
        self.assertEqual(n.shape, (11, 11, 3))
        self.assertEqual(np.count_nonzero((n == 0).all(axis=2)), 5)
        u, v = np.random.default_rng(262).uniform(size=(2, 18))
        got = np.einsum("ia,ib,abk->ik", bernstein(u, 10), bernstein(v, 10), n)
        w = np.einsum("ia,ib,ab->i", bernstein(u, 3), bernstein(v, 3), h[..., 3])
        frame = s.frame(4, 0.5 + 0.5 * u, 0.5 + 0.5 * v)
        np.testing.assert_allclose(
            got, np.cross(frame.du, frame.dv) * (0.25 * w**4)[:, None], atol=1e-14
        )

    def test_relative_bound(self):
        from mesh_surf._motion import displacement
        from mesh_surf._pole_normals import relative_bound

        s = cage()
        key = (4, 2)
        h = s._net(key)[0, 0]
        p = plan_control_moves(s, {1: [0.01, 0.01, 0.01]}, relative=True)
        low, angle = relative_bound(h, displacement(p)._net(key)[0, 0], (1, 1))
        self.assertGreater(low, 0.97)
        self.assertLess(angle, 0.03)
        x = 1 - np.geomspace(1.0e-6, 0.5, 42)
        self.assertGreaterEqual(p.fold_sample(4, x, x).ratio.min(), low)
        self.assertLessEqual(p.normal_rotation(4, x, x).max(), angle)
        self.assertIsNone(relative_bound(h, h, (0, 0)))

    def test_opt_in_motion(self):
        p = shift(cage())
        self.assertFalse(p.check_motion().clear)
        report = p.check_motion(allow_poles=True, min_area_ratio=0.999, max_angle=0.001)
        self.assertTrue(report.allow_poles and report.clear)
        with self.assertRaises(TypeError):
            p.check_motion(allow_poles=1)
        p.apply(guard=report, collision_guard=p.check_collisions(include_neighbors=True))
        s = cage()
        fold = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        self.assertFalse(fold.check_motion(allow_poles=True).clear)

    def test_refine_active_pole(self):
        s = cage()
        h = s.insert_face_point(1)
        p = plan_control_moves(s, {h: [0, 0, 0.003]}, relative=True)
        self.assertFalse(p.check_motion(allow_poles=True).clear)
        r = p.check_motion(allow_poles=True, max_depth=3)
        self.assertLess(r.boxes_checked, 100)
        self.assertTrue(r.clear)
        self.assertGreater(r.area_lower, 0.0)
        r = p.check_motion(allow_poles=True, max_depth=7, max_boxes=3)
        self.assertTrue(r.budget_exhausted and not r.clear)

    def test_uniform_scaling_retains_normal(self):
        from mesh_surf._motion import displacement
        from mesh_surf._pole_normals import relative_bound

        s = cage()
        for scale in (0.5, 2.0, -1.0):
            p = plan_control_moves(s, {i: x * scale for i, x in s.control_points.items()})
            k = (4, 2)
            lower, turn = relative_bound(s._net(k)[0, 0], displacement(p)._net(k)[0, 0], (1, 1))
            if scale < 0:
                self.assertLessEqual(lower, 0)
            else:
                self.assertAlmostEqual(lower, min(scale**2, 1.0), places=5)
                self.assertLess(turn, 1e-5)

    def test_quarter_turn_projected_area(self):
        from mesh_surf._pole_normals import relative_bound

        h = np.ones((4, 4, 4))
        h[..., :2] = np.moveaxis(np.mgrid[:4, :4], 0, -1)
        d = h.copy()
        d[..., 0] = -h[..., 0] - h[..., 1]
        d[..., 1] = h[..., 0] - h[..., 1]
        d[..., 2] = 0
        area, angle = relative_bound(h, d, None)
        self.assertLessEqual(area, 0.5)
        self.assertAlmostEqual(area, 0.5, places=8)
        self.assertLess(angle, 1e-8)

    def test_limit_fold_sample(self):
        s = cage()
        p = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        with self.assertRaises(ValueError):
            p.fold_sample(4, 1, 1)
        r = p.fold_sample(4, [0.8, 1], 1, allow_poles=True)
        np.testing.assert_allclose(r.ratio, 0, atol=1e-14)
        np.testing.assert_allclose(r.fraction, 0.5)
        self.assertAlmostEqual(shift(s).fold_sample(4, 1, 1, allow_poles=True).ratio, 1.0)

    def test_pole_probe(self):
        from mesh_surf._lr import Cell
        from mesh_surf._motion_bounds import MotionIssue, _probe

        s = cage()
        p = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        issue = MotionIssue(4, Cell(0.5, 1, 0.5, 1), -np.inf, np.inf)
        w = _probe(p, [issue], 0.1, 0.5, 1, True)
        self.assertTrue(w.at_pole)
        self.assertEqual(w.uv, (1, 1))
        self.assertAlmostEqual(w.fraction, 0.5)
        self.assertEqual(w.reason, "area")

    def test_forward_normal_angle(self):
        from mesh_surf._pole_normals import normal_angle

        s = cage()
        h = s._net((4, 2))[0, 0]
        axis = s.normal(4, 1.0, 1.0)
        bound = normal_angle(h, axis, (1, 1))
        self.assertTrue(np.isinf(normal_angle(h, axis)))
        u, v = np.mgrid[0.5:1:23j, 0.5:1:23j]
        angle = np.arccos(np.clip(s.normal(4, u, v) @ axis, -1, 1))
        self.assertLessEqual(angle.max(), bound)
        self.assertLess(bound, np.pi / 2)

    def test_normal_cone_marks_singular_window(self):
        from mesh_surf import normal_cone

        s = cage()
        c = normal_cone(s, chart=4, allow_poles=True)
        self.assertTrue(c.bounded and c.contains_pole)
        self.assertFalse(c.regular)
        self.assertFalse(normal_cone(s, chart=4).bounded)
        u, v = np.mgrid[0:1:25j, 0:1:25j]
        actual = np.arccos(np.clip(s.normal(4, u, v) @ c.axis, -1, 1))
        self.assertLessEqual(actual.max(), c.half_angle)

    def test_batch_pole_cones(self):
        from mesh_surf import normal_cone, normal_cones

        s = cage()
        windows = [(0.2, 0.3, 0.3, 0.4), (0.5, 1, 0.5, 1), (0, 1, 0, 1)]
        for opt in [False, True]:
            batch = normal_cones(s, windows, chart=4, allow_poles=opt)
            self.assertEqual([c.contains_pole for c in batch], [False, True, True])
            for c in batch:
                ref = normal_cone(s, c.bounds, chart=4, allow_poles=opt)
                self.assertEqual(c.bounded, ref.bounded)
                self.assertAlmostEqual(c.half_angle, ref.half_angle)

    def test_obtuse_pole_reference(self):
        from mesh_surf import normal_cone

        s = cage()
        direction = -s.normal(4, 1, 1)
        c = normal_cone(s, (0.5, 1, 0.5, 1), chart=4, allow_poles=True, direction=direction)
        self.assertTrue(c.bounded)
        self.assertAlmostEqual(c.half_angle, np.pi)
        self.assertFalse(c.regular)

    def test_trimmed_pole_normal_bounds(self):
        if __package__:
            from .test_trim import whole
        else:
            from test_trim import whole
        view = whole(cage())
        options = {"chord_tolerance": 1.0, "normal_tolerance": 1.0, "bound_normals": True}
        self.assertEqual(view.tessellate(**options).reason, "singular_parameter")
        r = view.tessellate(allow_poles=True, **options)
        self.assertFalse(r.truncated)
        self.assertLess(r.normal_bound, 1.0)
        with self.assertRaises(ValueError):
            view.tessellate(allow_poles=True)

    def test_cube_angle_refinement(self):
        if __package__:
            from .test_spline_mesh import cube
            from .test_trim import whole
        else:
            from test_spline_mesh import cube
            from test_trim import whole
        m = whole(cube()).tessellate(
            chord_tolerance=1.0,
            normal_tolerance=0.5,
            bound_normals=True,
            allow_poles=True,
            max_depth=4,
        )
        self.assertFalse(m.truncated)
        self.assertLessEqual(m.normal_bound, 0.5)
        self.assertTrue(np.all(m.normal_bounds >= m.normal_errors))

    def test_property_tessellation(self):
        from mesh_surf import tessellate_to_properties

        if __package__:
            from .test_trim import whole
        else:
            from test_trim import whole
        r = tessellate_to_properties(
            whole(cage()),
            mass_tolerance=0.1,
            chord_tolerance=0.2,
            normal_tolerance=1.0,
            bound_normals=True,
            allow_poles=True,
            max_elements=3000,
        )
        self.assertTrue(r.converged and r.check.passed)
        self.assertLessEqual(r.mesh.normal_bound, 1.0)

    def test_reuse_repeated_pole_windows(self):
        from unittest.mock import patch

        import mesh_surf._pole_normals as normals
        from mesh_surf import normal_cones

        with patch.object(normals, "normal_net", wraps=normals.normal_net) as spy:
            batch = normal_cones(cage(), [(0.5, 1, 0.5, 1)] * 8, chart=4, allow_poles=True)
        self.assertEqual(spy.call_count, 1)
        self.assertTrue(all(c.bounded for c in batch))

    def test_narrow_pole_cones(self):
        from mesh_surf import normal_cones

        s = cage()
        spans = (1e-4, 1e-8, 1e-12)
        cones = normal_cones(s, [(1 - w, 1, 1 - w, 1) for w in spans], chart=4, allow_poles=True)
        for c, w in zip(cones, spans, strict=True):
            self.assertTrue(c.contains_pole)
            self.assertLess(c.half_angle, 0.1 * w + 1e-7)
            n = s.normal(4, 1, 1)
            self.assertLessEqual(np.linalg.norm(np.cross(c.axis, n)), c.half_angle)

    def test_subnormal_spoke_weights_reuse_parent(self):
        from mesh_surf import normal_cones

        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        s = cube()
        cones = normal_cones(
            s,
            [(0, d, 0, d) for d in (0.5, 1e-108, 1e-155)],
            chart=0,
            direction=s.normal(0, 0, 0),
            allow_poles=True,
        )
        self.assertTrue(cones[0].bounded)
        for c in cones[1:]:
            self.assertEqual(c.half_angle, cones[0].half_angle)

    def test_travel_and_shape_change(self):
        s = cage()
        for travel, limit in [(1e-5, 1e-10), (1e4, 1e-3)]:
            report = shift(s, (0, 0, travel)).check_motion(
                max_angle=limit, min_area_ratio=1 - limit, allow_poles=True
            )
            self.assertTrue(report.clear)
        # An inversion with a large common translation still collapses.
        m = plan_control_moves(s, {i: [0, 0, 1e4] - p for i, p in s.control_points.items()})
        self.assertFalse(m.check_motion(allow_poles=True).clear)

    def test_regular_cubic_turn(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
            [(0, 1, 2, 3)],
            weights=[1, 0.8, 1.3, 0.75],
        )
        move = plan_control_moves(s, {i: [-y, x, z] for i, (x, y, z) in s.control_points.items()})
        report = move.check_motion(max_angle=1e-7, min_area_ratio=0.49)
        self.assertTrue(report.clear)
        self.assertAlmostEqual(report.area_lower, 0.5)
        self.assertFalse(move.check_motion(min_area_ratio=0.51).clear)

    def test_multispan_panel_rotation(self):
        from mesh_surf import SplinePanel

        i, j = np.mgrid[:6, :5]
        s = SplinePanel(np.stack((i, j, 0 * i), axis=-1), weights=1 + 0.04 * i - 0.02 * j)
        move = plan_control_moves(s, {k: [-y, x, z] for k, (x, y, z) in s.control_points.items()})
        report = move.check_motion(max_angle=1e-7, min_area_ratio=0.49)
        self.assertTrue(report.clear)
        self.assertEqual(report.boxes_checked, 6)
        self.assertAlmostEqual(report.area_lower, 0.5)
        self.assertFalse(move.check_motion(min_area_ratio=0.51).clear)

    def test_normal_on_underflowing_spokes(self):
        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        s = cube()
        x = np.array([1e-170, 0, 1, 1e-210, 0.3])
        y = np.array([0, 1e-200, 1e-300, 1, 0.4])
        f = s.frame(0, x, y)
        expected = s.normal(0, np.where(x < 1e-145, 0, x), np.where(y < 1e-145, 0, y))
        np.testing.assert_allclose(f.normal, expected, atol=1e-14)
        jet = s.derivatives(0, x, y)
        np.testing.assert_array_equal(f.du, jet.du)
        np.testing.assert_array_equal(f.dv, jet.dv)

    def test_intrinsic_pole_sites(self):
        from mesh_surf import CubicPole

        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        s = cage()
        (p,) = s.poles
        self.assertEqual(p, CubicPole("face", 1, ((4, 1, 1), (5, 1, 1), (6, 1, 1))))
        s.insert_face_point(p.index)
        self.assertEqual(s.poles, (p,))
        self.assertEqual(cage("regular").poles, ())
        self.assertEqual(cage("g2").poles, ())
        s = cube()
        self.assertEqual([p.index for p in s.poles], list(range(8)))
        for p in s.poles:
            self.assertEqual((p.kind, p.valence), ("vertex", 3))
            for site in p.sites:
                np.testing.assert_allclose(s.point(*site), s.point(*p.sites[0]), atol=1e-14)

    def test_leading_tangent_frame(self):
        from mesh_surf import TangentFrame

        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        s = cube()
        x, y = np.array([0, 1, 1, 0, 0.2]), np.array([0, 0, 1, 1, 0.7])
        f = s.tangent_frame(0, x, y)
        self.assertIsInstance(f, TangentFrame)
        np.testing.assert_array_equal(f.at_pole, [True] * 4 + [False])
        jet = s.derivatives(0, x, y)
        for field, t, d, dd in [
            (f.tangent_u, x, jet.du, jet.duu),
            (f.tangent_v, y, jet.dv, jet.dvv),
        ]:
            np.testing.assert_allclose(
                field, np.where(f.at_pole[:, None], (1 - 2 * t[:, None]) * dd, d)
            )
        n = np.cross(f.tangent_u, f.tangent_v)
        np.testing.assert_allclose(n / np.linalg.norm(n, axis=1, keepdims=True), f.normal)
        self.assertEqual(s.tangent_frame(0, [], 0).at_pole.shape, (0,))
        self.assertFalse(cage("regular").tangent_frame(4, 1, 1).at_pole)

    def test_trim_and_move_tangents(self):
        if __package__:
            from .test_trim import plane, whole
        else:
            from test_trim import plane, whole
        for s, site in [(cage(), (4, [1, 0.5], 1)), (plane(), ([0, 0.5], 1))]:
            view = whole(s)
            frame = view.tangent_frame(*site)
            np.testing.assert_array_equal(frame.at_pole, [len(site) == 3, False])
            m = shift(s)
            new = m.tangent_frame(*site)
            m.apply()
            for a, b in zip(new, s.tangent_frame(*site), strict=True):
                np.testing.assert_allclose(a, b)
            for old in (view, m):
                with self.assertRaisesRegex(ValueError, "stale"):
                    old.tangent_frame(*site)

    def test_motion_uses_local_spokes(self):
        from unittest.mock import patch

        import mesh_surf.spline_mesh as module
        from mesh_surf._motion import orientation_vectors

        s = cage()
        with patch.object(module, "fields_for", wraps=module.fields_for) as fields:
            args = (4, [0.2, 1], [0.1, 1])
            vectors = orientation_vectors(s, args, "++", True)
            self.assertEqual([call.args[-1] for call in fields.call_args_list], [1, 2])
        for a, b in zip(vectors, s.tangent_frame(*args)[1:3], strict=True):
            np.testing.assert_array_equal(a, b)

    def test_pole_normal_jacobian(self):
        from mesh_surf import normal_jacobian

        s = cage()
        (pole,) = s.poles
        direction = np.array([0.1, -0.3, 0.2])
        move = plan_control_moves(s, {2: 1e-6 * direction}, relative=True)
        for site in pole.sites:
            jac = normal_jacobian(s, *site, allow_poles=True)
            np.testing.assert_allclose(sum(jac.values()), 0, atol=1e-13)
            observed = (move.frame(*site).normal - s.normal(*site)) / 1e-6
            np.testing.assert_allclose(jac[2] @ direction, observed, atol=1e-7)
        with self.assertRaises(TypeError):
            normal_jacobian(s, *site, allow_poles=1)

    def test_normal_weight_response(self):
        from mesh_surf import SplinePanel, normal_weight_derivatives

        i, j = np.mgrid[:4, :4]
        panel = SplinePanel(np.stack((i, j, i * j), axis=2) + 2.0**38)
        for s, site in [(panel, (0.4, 0.5)), (cage(), (4, 1, 1)), (cage(), (4, 0.7, 0.9))]:
            jac = normal_weight_derivatives(s, *site, allow_poles=True)
            np.testing.assert_allclose(sum(jac.values()), 0, atol=1e-13)
            k = max(jac, key=lambda k: np.linalg.norm(jac[k]))
            w = s.weights[k]
            s.set_weight(k, w * np.exp(1e-5))
            pos = s.normal(*site)
            s.set_weight(k, w * np.exp(-1e-5))
            np.testing.assert_allclose((pos - s.normal(*site)) / 2e-5, jac[k], atol=1e-9)

    def test_oriented_constraints_at_pole(self):
        from mesh_surf import JetConstraint, JetEditor, RefinementError

        s = cage()
        site = (4, 1, 1)
        specs = [JetConstraint(site, c) for c in ("point", "tangent_u", "tangent_v")]
        editor = JetEditor(s, specs)
        self.assertEqual(editor.rank, 3)
        current = np.array(s.tangent_frame(*site)[:3])
        delta = np.eye(3) * 0.001
        for move in (editor.plan(current + delta), editor.plan(delta, relative=True)):
            np.testing.assert_allclose(move.tangent_frame(*site)[:3], current + delta, atol=1e-12)
            np.testing.assert_array_equal(move.frame(*site).du, 0)
        # Increasing u and the pure second derivative have opposite signs here.
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            JetEditor(s, [specs[1], JetConstraint(site, "duu")]).plan(
                np.ones((2, 3)), relative=True
            )

    def test_aim_shared_normal(self):
        from mesh_surf import SiteEditor

        s = cage()
        p = s.poles[0]
        site = p.sites[0]
        with self.assertRaises(ValueError):
            SiteEditor(s, site).plan_normal([0, 0, 1])
        with self.assertRaisesRegex(ValueError, "order"):
            SiteEditor(s, site, order=2, allow_poles=True)
        editor = SiteEditor(s, site, allow_poles=True)
        n = s.normal(*site) + [0, 0.01, 0]
        move = editor.plan_normal(n)
        self.assertEqual(move.rank, 3)
        original = s.point(*site)
        for a in p.sites:
            frame = move.frame(*a)
            np.testing.assert_allclose(frame.normal, n / np.linalg.norm(n), atol=1e-12)
            np.testing.assert_allclose(frame.point, original, atol=1e-13)
        move.apply(
            guard=move.check_motion(allow_poles=True, max_depth=1),
            collision_guard=move.check_collisions(include_neighbors=True, max_depth=1),
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            editor.plan_normal(n)

    def test_adaptive_hull_lifetime(self):
        from unittest.mock import patch

        import mesh_surf._pole_normals as normals
        from mesh_surf import normal_cone

        s = cage()
        with patch.object(normals, "normal_net", wraps=normals.normal_net) as spy:
            for i in range(2):
                c = normal_cone(s, (0.5, 1, 0.5, 1), chart=4, allow_poles=True, max_depth=2)
                self.assertEqual(c.boxes_checked, 21)
                self.assertEqual(spy.call_count, i + 1)
                s.set_weight(1, 1.04)

    def test_skip_known_rank_zero_intervals(self):
        from unittest.mock import patch

        from mesh_surf import normal_cones

        with patch("mesh_surf._normal_cone._enclose", side_effect=AssertionError):
            windows = [(0.5, 1, 0.5, 1)] * 2
            for allow in (False, True):
                batch = normal_cones(cage(), windows, chart=4, allow_poles=allow)
                self.assertTrue(all(c.contains_pole and c.bounded == allow for c in batch))

    def test_nested_profile_cells(self):
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._mesh_bounds import Cell, _subnet
        from mesh_surf._pole import polynomial, profile_cells

        s = cage()
        for k in range(3):
            h = s.insert_face_point(1)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.0001 * 16**-k])
        roots, nets, ctx = native_cells(s, [4], s._origin, second_order=False)[4][2]
        area = 0.0
        b = np.array([1, 3, 3, 1]) / 8
        for r, net in zip(roots, nets[0, 0], strict=True):
            root = Cell(*r)
            for cell in profile_cells(root, ctx.details):
                a, x, c, y = cell
                area += (x - a) * (y - c)
                h = polynomial(_subnet(net, root, cell), cell, ctx.details)
                q = np.einsum("i,j,ijk->k", b, b, h)
                p = s.point(4, (a + x) / 2, (c + y) / 2)
                np.testing.assert_allclose(q[:3] / q[3] + s._origin, p, rtol=0, atol=1e-14)
        self.assertEqual(area, 0.25)

    def test_preserve_repeated_block(self):
        from mesh_surf._mesh_bounds import Cell, _subnet, pole_subnet

        h = cage()._net((4, 2))[0, 0]
        root = Cell(0.5, 1, 0.5, 1)
        child = Cell(0.99, 1, 0.99, 1)
        net = pole_subnet(h, root, child)
        self.assertTrue((net[-2:, -2:] == h[-1, -1]).all())
        damaged = h.copy()
        damaged[-2, -2, 0] += 1e-10
        check = pole_subnet(damaged, root, child)
        np.testing.assert_array_equal(check, _subnet(damaged, root, child))
        self.assertFalse((check[-2:, -2:] == damaged[-1, -1]).all())

    def test_local_scale_after_nested_edits(self):
        from mesh_surf import normal_cone

        s = cage()
        for level in range(2):
            h = s.insert_face_point(1)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.0001 * 16**-level])
        c = normal_cone(s, (0.99, 1, 0.99, 1), chart=4, allow_poles=True)
        self.assertLess(c.half_angle, 0.002)
        self.assertFalse(c.regular)
        grid = np.linspace(0.99, 1, 13)
        actual = s.normal(4, grid[:, None], grid)
        self.assertLessEqual(np.arccos(np.clip(actual @ c.axis, -1, 1)).max(), c.half_angle)

    def test_normal_cones_across_profile_knots(self):
        from mesh_surf import normal_cones

        s = cage()
        for level in range(3):
            h = s.insert_face_point(1)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.0001 * 16**-level])
        windows = [(a, 1, a, 1) for a in (0, 0.5, 0.75, 0.875, 0.9375, 0.99)]
        for c in normal_cones(s, windows, chart=4, allow_poles=True):
            self.assertTrue(c.contains_pole and c.bounded)
            self.assertLess(c.half_angle, 0.25)
            grid = 1 - np.geomspace(1e-12, 1 - c.bounds[0], 43)
            n = s.normal(4, grid[:, None], grid)
            angles = np.arctan2(np.linalg.norm(np.cross(n, c.axis), axis=-1), n @ c.axis)
            self.assertLessEqual(angles.max(), c.half_angle)

    def test_spoke_normal_survives_vertex_insertion(self):
        if __package__:
            from .test_spline_mesh import cube
        else:
            from test_spline_mesh import cube
        s = cube()
        s.insert_segment(0, "u", 0.47)
        for i in range(3):
            handle = s.insert_vertex_point(0)
            for edit in (False, True):
                if edit:
                    s.set_control_point(handle, s.control_points[handle] + [0, 0.001, 0])
                    s.set_weight(handle, 0.97)
                for site in s.poles[0].sites:
                    chart = site[0]
                    normals = s.normal(chart, [1e-190, 0], [0, 1e-220])
                    np.testing.assert_allclose(normals, [s.normal(*site)] * 2, atol=1e-14)
