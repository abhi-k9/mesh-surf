"""Shared adaptive integration on spline domains."""

import unittest
from unittest.mock import patch

import numpy as np

from mesh_surf import SurfaceIntegration, surface_properties

if __package__:
    from .test_area import cylinder, plane, whole
else:
    from test_area import cylinder, plane, whole


class PropertyTests(unittest.TestCase):
    def test_one_batch(self):
        s = plane()
        view = whole(s)
        with patch.object(s, "_evaluate", wraps=s._evaluate) as spy:
            p = surface_properties(
                view,
                density=12,
                area_tolerance=1e-8,
                centroid_tolerance=1e-8,
                inertia_tolerance=1e-8,
            )
        self.assertTrue(p.converged)
        self.assertEqual(p.elements_checked, 2)
        self.assertEqual(spy.call_count, 1)
        for r, expected in zip(
            (p.area, p.centroid, p.inertia), (1.0, [0.5, 0.5, 0], np.diag([1, 1, 2])), strict=True
        ):
            self.assertEqual(r.error_interval(expected)[0], 0)
            self.assertEqual(r.elements_checked, 2)

    def test_independent_targets(self):
        s = cylinder()
        p = surface_properties(
            s, area_tolerance=0.1, inertia_tolerance=0.02, centroid_tolerance=0.02
        )
        self.assertTrue(p.converged)
        self.assertLessEqual(p.inertia.width, 0.02)
        self.assertLessEqual(p.area.width, 0.1)
        self.assertLessEqual(p.centroid.width, 0.02)
        r = surface_properties(s, area_tolerance=0.1, centroid_tolerance=1e-8, max_elements=85)
        self.assertEqual(r.unmet, ("centroid",))
        self.assertTrue(r.area.converged)
        self.assertEqual(r.centroid.reason, "element_limit")
        for invalid in (0, -1, np.inf, [1], True):
            with self.assertRaisesRegex(ValueError, "inertia_tolerance"):
                surface_properties(s, inertia_tolerance=invalid)

    def test_shared_local_center(self):
        from mesh_surf import _centroid

        with patch.object(_centroid, "local_mean", wraps=_centroid.local_mean) as solve:
            r = surface_properties(plane((2**48, 0, 0)))
        self.assertEqual(solve.call_count, 1)
        self.assertLess(r.inertia.width, 1e-9)
        self.assertEqual(r.inertia.error_interval(np.diag([1, 1, 2]) / 12)[0], 0)

    def test_unbalanced_targets(self):
        p = surface_properties(
            cylinder(),
            subdivision="directional",
            max_elements=300,
            max_depth=12,
            area_tolerance=0.002,
            centroid_tolerance=0.1,
            inertia_tolerance=0.1,
        )
        self.assertTrue(p.converged)
        self.assertLessEqual(p.area.width, 0.002)
        self.assertLessEqual(p.elements_checked, 300)
        self.assertEqual(p.area.error_interval(np.pi / 2)[0], 0)

    def test_extreme_tolerance(self):
        p = surface_properties(
            cylinder(), area_tolerance=1e-320, centroid_tolerance=0.1, max_elements=5
        )
        self.assertEqual(p.reason, "element_limit")
        self.assertIn("area", p.unmet)

    def test_mass_target(self):
        r = surface_properties(
            cylinder(), density=4, mass_tolerance=0.04, subdivision="directional"
        )
        self.assertTrue(r.converged)
        self.assertLessEqual(r.mass.width, 0.04)
        self.assertEqual(r.mass.error_interval(2 * np.pi)[0], 0)
        self.assertEqual(r.mass.elements_checked, r.area.elements_checked)
        limited = surface_properties(
            cylinder(), density=100, mass_tolerance=0.1, area_tolerance=0.1, max_elements=85
        )
        self.assertEqual(limited.unmet, ("mass",))
        self.assertEqual(limited.mass.reason, "element_limit")
        self.assertTrue(limited.area.converged)

    def test_partition_continuation(self):
        from mesh_surf._area import (
            _area_summary,
            _area_width,
            _integrate,
            _Partition,
            _quarters,
        )

        work = []

        def measure(boxes, labels):
            work.append(len(boxes))
            volume = np.prod(boxes[:, 1] - boxes[:, 0], axis=1)
            return np.column_stack((volume, volume + volume**2))

        def refine(state, cap):
            return _integrate(
                state,
                measure,
                4,
                cap,
                _quarters,
                _area_summary,
                _area_width,
                lambda r: r.width < 0.1,
            )

        state = _Partition.initial(np.array([[[0.0, 0.0], [1.0, 1.0]]]), np.array([-1]), measure, 1)
        coarse, state = refine(state, 5)
        self.assertEqual(coarse.reason, "element_limit")
        refined, state = refine(state, 21)
        self.assertTrue(refined.converged)
        self.assertEqual(work, [1, 4, 16])
        self.assertEqual(state.checked, 21)
        self.assertEqual(len(state.values), 16)

    def test_reusable_budget(self):
        s = cylinder()
        plan = SurfaceIntegration(s)
        with patch.object(s, "_evaluate", wraps=s._evaluate) as spy:
            a = plan.measure(area_tolerance=0.01, max_elements=85)
            self.assertFalse(a.converged)
            b = plan.measure(area_tolerance=0.01, max_elements=1500)
            self.assertTrue(b.converged)
            self.assertEqual(sum(len(c.args[0]) for c in spy.call_args_list), b.elements_checked)
            spy.reset_mock()
            p = plan.measure(density=2, about=[0, 0, 0])
            self.assertEqual(p.mass.error_interval(np.pi)[0], 0)
            spy.assert_not_called()
        with self.assertRaisesRegex(ValueError, "max_elements"):
            plan.measure(max_elements=2)

    def test_stale_plan(self):
        for trimmed in (False, True):
            s = plane()
            view = whole(s) if trimmed else s
            plan = SurfaceIntegration(view)
            plan.measure()
            s.set_weight(next(iter(s.weights)), 2.0)
            self.assertTrue(plan.stale)
            with self.assertRaisesRegex(ValueError, "stale"):
                plan.measure()

    def test_trial_accounting(self):
        plan = SurfaceIntegration(whole(cylinder()), subdivision="directional")
        self.assertEqual(plan.work.elements_checked, 0)
        r = plan.measure(max_elements=8, area_tolerance=0.001)
        self.assertEqual(r.reason, "element_limit")
        w = plan.work
        self.assertEqual((w.new_evaluations, w.active_elements, w.deepest_level), (8, 3, 1))
        plan.measure(about=[1, 0, 0])
        self.assertEqual(plan.work.new_evaluations, 0)
        self.assertEqual(w.elements_checked, 8)
        with self.assertRaises(ValueError):
            plan.measure(density=-1)
        self.assertEqual(w.active_elements, plan.work.active_elements)

    def test_partition_snapshots(self):
        for s, corners in ((cylinder(), 2), (whole(cylinder()), 3)):
            plan = SurfaceIntegration(s)
            with self.assertRaisesRegex(ValueError, "measure"):
                plan.cells()
            r = plan.measure(area_tolerance=0.1, max_elements=42)
            cells = plan.cells()
            n = plan.work.active_elements
            self.assertEqual(cells.uv_lower.shape, (n, corners, 2))
            self.assertTrue(np.all(cells.uv_lower <= cells.uv_upper))
            self.assertTrue(np.all(cells.charts == -1))
            low, high = cells.area_bounds.sum(axis=0)
            self.assertTrue(low <= np.pi / 2 <= high)
            self.assertLessEqual(r.area.width, high - low + 1e-12)
            self.assertFalse(cells.area_bounds.flags.writeable)
            plan.measure(area_tolerance=0.04, max_elements=5000)
            self.assertEqual(len(cells.levels), n)

    def test_axis_moments(self):
        r = surface_properties(plane(), density=12, about=[0, 0, 0])
        for direction, expected in (
            ([1e300, 0, 0], 4),
            ([0, 0, -1e-300], 8),
            ([1, 1, 0], 1),
            ([1, -1, 0], 7),
        ):
            moment = r.inertia.axis_moment(direction)
            self.assertEqual(moment.error_interval(expected)[0], 0)
            self.assertLess(moment.width, 1e-8)
        for invalid in ([0, 0, 0], [1, 2], [1, np.inf, 0]):
            with self.assertRaisesRegex(ValueError, "direction"):
                r.inertia.axis_moment(invalid)

    def test_principal_enclosures(self):
        square = surface_properties(plane(), density=12).inertia.principal()
        np.testing.assert_array_equal(square.isolated, [False, False, True])
        self.assertLess(square.width, 1e-8)
        r = surface_properties(plane(a=(2, 2, 0), b=(-1, 1, 0)), density=3).inertia.principal()
        self.assertTrue(r.isolated.all())
        self.assertTrue(np.all((r.lower <= [2, 8, 10]) & (r.upper >= [2, 8, 10])))
        self.assertFalse(r.lower.flags.writeable)

    def test_refine_to_principal_width(self):
        plan = SurfaceIntegration(cylinder())
        budget = plan.measure(principal_tolerance=0.025, max_elements=5)
        self.assertEqual(budget.unmet, ("principal",))
        self.assertEqual(budget.principal.reason, "element_limit")
        p = plan.measure(principal_tolerance=0.025)
        self.assertTrue(p.converged)
        self.assertLessEqual(p.principal.width, 0.025)
        m = np.pi / 2
        x = m / 2 - 1 / m
        y = 1 / m - 0.5
        exact = np.sort([x + m / 12 - y, x + m / 12 + y, 2 * x])
        self.assertTrue(np.all((p.principal.lower <= exact) & (exact <= p.principal.upper)))
        self.assertTrue(surface_properties(plane(), principal_tolerance=1e-8).converged)

    def test_faceted_reference(self):
        view = whole(plane())
        ref = np.array([1.0, 2.0, 3.0])
        p = surface_properties(view, about=ref, density=3)
        ref[0] = 100
        self.assertEqual(p.about, (1.0, 2.0, 3.0))
        diff = p.compare_facets(view.tessellate())
        for interval in (diff.mass, diff.centroid, diff.inertia):
            self.assertEqual(interval[0], 0.0)
            self.assertLess(interval[1], 1e-8)

    def test_coarse_cylinder_discrepancy(self):
        c = cylinder()
        p = surface_properties(
            c, density=2, mass_tolerance=0.02, centroid_tolerance=0.01, inertia_tolerance=0.02
        )
        d = p.compare_facets(whole(c).tessellate(chord_tolerance=1.0))
        self.assertTrue(0 < d.mass[0] <= np.pi - 2 * np.sqrt(2) <= d.mass[1])
        self.assertGreater(d.centroid[0], 0.15)
        self.assertGreater(d.inertia[0], 0.1)

    def test_three_way_decision(self):
        from mesh_surf import FacetDiscrepancy

        errors = FacetDiscrepancy((0.01, 0.02), (0.1, 0.2), (0.0, 0.5))
        p = errors.check(mass_tolerance=0.02)
        self.assertTrue(p.decided and p.passed)
        f = errors.check(mass_tolerance=0.005, centroid_tolerance=0.1)
        self.assertTrue(f.decided)
        self.assertEqual(f.exceeded, ("mass",))
        self.assertEqual(f.unresolved, ("centroid",))
        self.assertFalse(errors.check(centroid_tolerance=0.1).decided)
        self.assertFalse(errors.check(inertia_tolerance=0.1).passed)
        for opts in ({}, {"mass_tolerance": np.nan}):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                errors.check(**opts)

    def test_decision_guided_refinement(self):
        s = cylinder()
        plan = SurfaceIntegration(s)
        coarse = whole(s).tessellate(chord_tolerance=1.0)
        first = plan.check_facets(coarse, mass_tolerance=0.05, max_elements=1)
        self.assertFalse(first.decided)
        self.assertEqual(first.reason, "element_limit")
        bad = plan.check_facets(coarse, mass_tolerance=0.05)
        self.assertTrue(bad.decided)
        self.assertEqual(bad.exceeded, ("mass",))
        self.assertLess(plan.work.elements_checked, 500)
        good = plan.check_facets(coarse, mass_tolerance=0.4)
        self.assertTrue(good.passed)
        self.assertEqual(plan.work.new_evaluations, 0)
        fine = whole(s).tessellate(chord_tolerance=0.01)
        check = plan.check_facets(
            fine, mass_tolerance=0.02, centroid_tolerance=0.02, inertia_tolerance=0.02
        )
        self.assertTrue(check.passed)
        self.assertTrue(plan.measure().converged)

    def test_independent_revision_history(self):
        plan = SurfaceIntegration(plane())
        original = plan.measure()
        for array in (original.centroid.lower, original.inertia.lower):
            array.setflags(write=True)
            array[:] = 1000
        recovered = plan.measure()
        self.assertEqual(recovered.centroid.error_interval([0.5, 0.5, 0])[0], 0)
        self.assertEqual(recovered.inertia.error_interval(np.diag([1.0, 1.0, 2.0]) / 12)[0], 0)
        shifted = plan.measure(density=12, about=[0.0, 0.0, 0.0])
        self.assertEqual(
            shifted.inertia.error_interval(np.array([[4, -3, 0], [-3, 4, 0], [0, 0, 8]]))[0], 0
        )
        self.assertLessEqual(shifted.area.width, recovered.area.width)
        self.assertEqual(plan.work.new_evaluations, 0)
        with self.assertRaisesRegex(ValueError, "density"):
            plan.measure(density=np.complex128(1 + 2j))

    def test_noop_refresh(self):
        plan = SurfaceIntegration(plane())
        plan.measure()
        self.assertGreater(plan.work.new_evaluations, 0)
        self.assertEqual(plan.refresh(), 0)
        self.assertEqual(plan.work.new_evaluations, 0)
