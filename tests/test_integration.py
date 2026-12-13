"""Higher-order integration against independently known areas."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, surface_area, surface_centroid, surface_inertia

if __package__:
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_spatial import plane, sheet
    from .test_trim import whole
else:
    from test_creases import ridge
    from test_panel import cylinder
    from test_spatial import plane, sheet
    from test_trim import whole


class CenteredTests(unittest.TestCase):
    def test_rational_arc(self):
        s = cylinder()
        opts = {"subdivision": "directional", "area_tolerance": 0.01, "max_elements": 200}
        r = surface_area(s, method="centered", **opts)
        self.assertTrue(r.converged)
        self.assertTrue(r.lower <= np.pi / 2 <= r.upper)
        self.assertFalse(surface_area(s, **opts).converged)
        with self.assertRaisesRegex(ValueError, "method"):
            surface_area(s, method="midpoint")

    def test_singular_fallback(self):
        fold = SplinePanel([[[x, y, 0.0] for y in (0, 1)] for x in (0, 1, 0)], degree=(2, 1))
        self.assertEqual(surface_area(fold, method="centered"), surface_area(fold))
        r = surface_area(fold, method="centered", area_tolerance=0.001)
        self.assertTrue(r.lower <= 1 <= r.upper)
        self.assertTrue(r.converged)

    def test_triangle_centers(self):
        trim = whole(cylinder())
        r = surface_area(trim, area_tolerance=0.1, method="centered", max_elements=200)
        self.assertTrue(r.converged)
        self.assertTrue(r.lower <= np.pi / 2 <= r.upper)
        self.assertFalse(surface_area(trim, area_tolerance=0.1, max_elements=200).converged)

    def test_crease_cut_or_full_range(self):
        exact = np.hypot(1, 0.37) + np.hypot(1, 0.63)
        trim = whole(ridge())
        for limit in (2, 4):
            r = surface_area(trim, area_tolerance=1e-8, method="centered", max_elements=limit)
            self.assertTrue(r.lower <= exact <= r.upper)
            self.assertEqual(r.elements_checked, limit)
            self.assertEqual(r.converged, limit == 4)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            surface_area(trim, max_elements=1)

    def test_last_representable_strip(self):
        a = 1.0
        b = np.nextafter(a, 2.0)
        panel = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in [(0, 0), (0.5, 1), (1, 0)]],
            knots=([0, 0, 0, 1, 1, 1], [a, a, b, b]),
            degree=(2, 1),
        )
        opts = {"area_tolerance": 0.2, "max_elements": 129}
        r = surface_area(panel, subdivision="directional", **opts)
        self.assertTrue(r.converged)
        self.assertTrue(r.lower <= np.sqrt(5) / 2 + np.arcsinh(2) / 4 <= r.upper)
        self.assertEqual(surface_area(panel, **opts).reason, "parameter_precision")

    def test_mixed_axis_costs(self):
        b = np.nextafter(1.0, 2.0)
        knots = ([0, 0, 0, 1, 1, 1], [1, 1, b, 2, 2])
        panel = SplinePanel(
            [[[x, y, z] for y in (0, 1, 2)] for x, z in [(0, 0), (0.5, 1), (1, 0)]],
            degree=(2, 1),
            knots=knots,
        )
        r = surface_area(panel, subdivision="directional", max_elements=4, area_tolerance=0.001)
        self.assertEqual(r.elements_checked, 4)
        self.assertEqual(r.reason, "element_limit")
        self.assertTrue(r.lower <= np.sqrt(5) + np.arcsinh(2) / 2 <= r.upper)


class CentroidTests(unittest.TestCase):
    def check(self, r, exact):
        self.assertTrue(np.all((r.lower <= exact) & (exact <= r.upper)), r)
        self.assertFalse(r.upper.flags.writeable)

    def test_mean_of_image(self):
        for s in (plane(), sheet(), whole(plane())):
            r = surface_centroid(s, tolerance=0.15)
            self.check(r, [0.5, 0.5, 0])
            self.assertTrue(r.converged)
            self.assertLessEqual(r.width, 0.15)
        r = surface_centroid(cylinder(), tolerance=0.15)
        self.check(r, [2 / np.pi, 2 / np.pi, 0.5])
        self.assertTrue(r.converged)

    def test_limits(self):
        r = surface_centroid(cylinder(), max_elements=5, tolerance=0.001)
        self.assertEqual(r.reason, "element_limit")
        self.check(r, [2 / np.pi, 2 / np.pi, 0.5])
        with self.assertRaisesRegex(ValueError, "tolerance"):
            surface_centroid(plane(), tolerance=0)

    def test_constant_density_centroid(self):
        s = plane(a=(1, 0, 3), b=(0, 4, 0))
        for view, limit in ((s, 1), (whole(s), 2)):
            r = surface_centroid(view, tolerance=1e-8, max_elements=limit)
            self.check(r, [0.5, 2, 1.5])
            self.assertTrue(r.converged)
            self.assertEqual(r.elements_checked, limit)

    def test_nonuniform_density(self):
        trapezoid = SplinePanel(
            [[[i, j * (1 + i), 0] for j in range(2)] for i in range(2)], degree=1
        )
        r = surface_centroid(trapezoid, tolerance=0.02)
        self.assertTrue(r.converged)
        self.check(r, [5 / 9, 7 / 9, 0])

    def test_weight_correlation(self):
        from mesh_surf._centroid import summarize

        p = np.array([[0, 0, 4], [3, 0, 4], [6, 0, 4]])
        weights = np.array([[1, 2], [1, 4], [1, 2]])
        r = summarize(np.zeros(3), np.column_stack((weights, p, p)), 3, None)
        self.assertAlmostEqual(r.lower[0], 2.25)
        self.assertAlmostEqual(r.upper[0], 3.75)
        self.assertAlmostEqual(r.upper[2], 4.0)

    def test_translated_window(self):
        x = 2**40
        s = plane((x, 0, 0))
        r = surface_centroid(s, (0.25, 0.5, 0, 1), tolerance=0.001)
        self.check(r, [x + 0.375, 0.5, 0])
        self.assertTrue(r.converged)

    def test_centroid_discrepancy(self):
        r = surface_centroid(cylinder(), tolerance=0.01)
        expected = np.array([2 / np.pi, 2 / np.pi, 0.5])
        self.assertEqual(r.error_interval(expected)[0], 0)
        a, b = r.error_interval([0.5, 0.5, 0.5])
        self.assertTrue(0 < a <= np.sqrt(2) * (2 / np.pi - 0.5) <= b)
        for invalid in (3, [1, 2], [1, 2, np.nan]):
            with self.assertRaisesRegex(ValueError, "point"):
                r.error_interval(invalid)


class InertiaTests(unittest.TestCase):
    def check(self, r, expected):
        self.assertTrue(np.all((r.lower <= expected) & (expected <= r.upper)), r)
        self.assertTrue(r.converged)
        self.assertFalse(r.upper.flags.writeable)
        np.testing.assert_array_equal(r.upper, r.upper.T)

    def test_planar_axes(self):
        self.check(surface_inertia(plane(), density=12, tolerance=0.05), np.diag([1, 1, 2]))
        self.check(
            surface_inertia(sheet(), about=[0, 0, 0], tolerance=0.05),
            np.array([[1 / 3, -0.25, 0], [-0.25, 1 / 3, 0], [0, 0, 2 / 3]]),
        )

    def test_cylinder_tensor(self):
        m = np.pi / 2
        x = m / 2 - 1 / m
        y = 1 / m - 0.5
        for s in (cylinder(), whole(cylinder())):
            r = surface_inertia(s, tolerance=0.02)
            self.check(r, np.array([[x + m / 12, y, 0], [y, x + m / 12, 0], [0, 0, 2 * x]]))
            self.assertLessEqual(r.width, 0.02)

    def test_limits(self):
        r = surface_inertia(cylinder(), max_elements=5, tolerance=1e-5)
        self.assertEqual(r.reason, "element_limit")
        for bad in ({"about": [0, 1]}, {"density": np.nan}, {"density": 0}, {"tolerance": -1}):
            with self.assertRaises(ValueError):
                surface_inertia(plane(), **bad)

    def test_exact_affine_covariance(self):
        from mesh_surf import facet_mass_properties

        panel = plane((0, 0, 1), (2, 0, 1), (1, 3, 0))
        view = whole(panel)
        expected = facet_mass_properties(view.tessellate()).inertia
        for s, n in ((panel, 1), (view, 2)):
            r = surface_inertia(s, tolerance=1e-8, max_elements=n)
            self.check(r, expected)
            self.assertEqual(r.elements_checked, n)

    def test_tensor_discrepancy(self):
        r = surface_inertia(plane(), density=12)
        exact = np.diag([1, 1, 2])
        self.assertEqual(r.error_interval(exact)[0], 0)
        a, b = r.error_interval(exact + np.ones((3, 3)))
        self.assertTrue(0 < a <= 3 <= b)
        with self.assertRaisesRegex(ValueError, "tensor"):
            r.error_interval([1, 2, 3])

    def test_retained_hole(self):
        from mesh_surf import TrimmedSurface, facet_mass_properties

        if __package__:
            from .test_area import bowl, partition
        else:
            from test_area import bowl, partition
        s = plane()
        report = partition(s, bowl(-0.04))
        trim = TrimmedSurface(s, report, keep=report.locate(0, 0))
        result = surface_inertia(trim, tolerance=1e-8)
        self.check(result, facet_mass_properties(trim.tessellate()).inertia)

    def test_one_jet_per_batch(self):
        from unittest.mock import patch

        for measure in (surface_inertia, surface_centroid):
            s = plane()
            view = whole(s)
            with patch.object(s, "_evaluate", wraps=s._evaluate) as spy:
                r = measure(view)
                self.assertTrue(r.converged)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(spy.call_args.args[-1], 1)

    def test_compensating_area_and_density_scales(self):
        for span, density in [(1e-100, 1e200), (1e100, 1e-200)]:
            s = plane(a=(span, 0, 0), b=(0, span, 0))
            expected = np.diag([1.0, 1.0, 2.0]) * (span**2 / 12)
            r = surface_inertia(s, density=density)
            self.check(r, expected)
            self.assertLess(r.width, 1e-10 * span**2)

    def test_extreme_parameter_units(self):
        for h in (1e-170, 1e170):
            knots = [0.0, 0.0, h, h]
            s = SplinePanel(
                [[[i, j, 0] for j in (0, 1)] for i in (0, 1)], degree=1, knots=(knots, knots)
            )
            self.check(surface_inertia(s), np.diag([1.0, 1.0, 2.0]) / 12)
