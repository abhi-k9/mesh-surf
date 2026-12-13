"""Area checks on rational splines, native windows and control cages."""

import unittest
from dataclasses import replace

import numpy as np

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    assemble_shell,
    classify_solid,
    surface_area,
)

if __package__:
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_shell import box
    from .test_spatial import bowl, plane, sheet
    from .test_spline_mesh import mixed
    from .test_trim import partition, whole
else:
    from test_creases import ridge
    from test_panel import cylinder
    from test_shell import box
    from test_spatial import bowl, plane, sheet
    from test_spline_mesh import mixed
    from test_trim import partition, whole


class AreaTests(unittest.TestCase):
    def contains(self, result, value):
        self.assertLessEqual(result.lower, value)
        self.assertGreaterEqual(result.upper, value)

    def test_native_window_translation_and_orientation(self):
        s = SplinePanel(
            [[[x + 2**40, y, z] for x, z in ((0, 0), (3, 4))] for y in (0, 2)],
            degree=1,
            knots=([-3, -3, 7, 7], [10, 10, 11, 11]),
        )
        r = surface_area(s, (-1, 4, 10, 10.5))
        self.contains(r, 2.5)
        self.assertLess(r.width, 1e-10)
        self.contains(surface_area(sheet(), chart=0), 1.0)
        with self.assertRaisesRegex(ValueError, "bounds"):
            surface_area(s, (0, 1, 0, 1))

    def test_crease_counts_both_sides(self):
        result = surface_area(ridge())
        self.contains(result, np.hypot(1, 0.37) + np.hypot(1, 0.63))
        self.assertEqual(result.elements_checked, 2)
        self.assertLess(result.width, 1e-10)

    def test_quarter_cylinder_convergence_and_limits(self):
        s = cylinder()
        initial = surface_area(s)
        r = surface_area(s, area_tolerance=0.2)
        self.assertTrue(r.converged)
        self.contains(r, np.pi / 2)
        self.assertLessEqual(r.width, 0.2)
        for args, reason in (
            ({"max_elements": 16}, "element_limit"),
            ({"max_depth": 1}, "depth_limit"),
        ):
            limited = surface_area(s, area_tolerance=0.01, **args)
            self.assertEqual(limited.reason, reason)
            self.assertLessEqual(limited.elements_checked, 16)
            self.assertLessEqual(limited.width, initial.width)
            self.contains(limited, np.pi / 2)
        for bad in (0, -1.0, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "area_tolerance"):
                surface_area(s, area_tolerance=bad)

    def test_all_mixed_charts_share_one_accuracy_budget(self):
        mesh = mixed(corner_rule="g2")
        parts = [surface_area(mesh, chart=i) for i in range(7)]
        whole = surface_area(mesh)
        self.assertAlmostEqual(whole.lower, sum(x.lower for x in parts))
        self.assertAlmostEqual(whole.upper, sum(x.upper for x in parts))
        limited = surface_area(mesh, area_tolerance=1e-5, max_elements=200)
        self.assertLessEqual(limited.elements_checked, 200)
        self.assertLess(limited.width, whole.width)
        self.assertEqual(limited.reason, "element_limit")
        with self.assertRaisesRegex(ValueError, "chart"):
            surface_area(mesh, (0.1, 0.5, 0.1, 0.8))
        with self.assertRaisesRegex(ValueError, "max_elements"):
            surface_area(mesh, max_elements=2)

    def test_retained_hole_and_complement(self):
        s = plane()
        report = partition(s, bowl(-0.04))
        outside = TrimmedSurface(s, report, keep=report.locate(0, 0))
        r = surface_area(outside)
        self.contains(r, outside.regions[0].uv_area)
        self.assertLess(r.width, 1e-9)
        self.contains(surface_area(TrimmedSurface(s, report, keep=[0, 1])), 1.0)
        with self.assertRaisesRegex(ValueError, "domain"):
            surface_area(outside, chart=0)
        s.set_control_point(next(iter(s.control_points)), [0, 0, 0.2])
        with self.assertRaisesRegex(ValueError, "stale"):
            surface_area(outside)

    def test_curved_trim_subdivision(self):
        s = whole(cylinder())
        r = surface_area(s, area_tolerance=0.3)
        self.assertTrue(r.converged)
        self.contains(r, np.pi / 2)
        self.assertGreater(r.elements_checked, 2)

    def test_axis_selection_and_trial_accounting(self):
        s = cylinder()
        r = surface_area(s, area_tolerance=0.1, max_elements=300, subdivision="directional")
        self.assertTrue(r.converged)
        self.contains(r, np.pi / 2)
        self.assertLessEqual(r.elements_checked, 300)
        limited = surface_area(s, area_tolerance=0.1, max_elements=5, subdivision="directional")
        self.assertEqual(limited.elements_checked, 5)
        self.assertEqual(limited.reason, "element_limit")
        with self.assertRaisesRegex(ValueError, "subdivision"):
            surface_area(s, subdivision="bad")

    def test_large_skew_and_extreme_native_units(self):
        # Column scales multiply to 1e312 but the area is 1e306.
        skew = SplinePanel(
            [[[1e156 * (i + j), 1e150 * j, 0] for j in (0, 1)] for i in (0, 1)], degree=1
        )
        r = surface_area(skew)
        self.contains(r, 1e306)
        self.assertLess(r.width / 1e306, 1e-5)
        # The product of both native spans is outside binary64 range.
        for h in (1e170, 1e-170):
            knots = [0.0, 0.0, h, h]
            s = SplinePanel(
                [[[i, j, 0] for j in (0, 1)] for i in (0, 1)], degree=1, knots=(knots, knots)
            )
            result = surface_area(s)
            self.contains(result, 1.0)
            self.assertLess(result.width, 1e-10)

    def test_directional_trim_extrusion_and_budget(self):
        s = whole(
            SplinePanel(
                [[[i * 0.5, y, z] for y in (0, 1)] for i, z in enumerate([0, 1, 0])], degree=(2, 1)
            )
        )
        exact = 0.5 * np.sqrt(5) + 0.25 * np.arcsinh(2.0)
        result = surface_area(
            s, subdivision="directional", area_tolerance=0.15, max_depth=16, max_elements=1500
        )
        self.assertTrue(result.converged)
        self.contains(result, exact)
        self.assertLessEqual(result.width, 0.15)
        limited = surface_area(s, subdivision="directional", area_tolerance=0.02, max_elements=8)
        self.assertEqual(limited.elements_checked, 8)
        self.assertEqual(limited.reason, "element_limit")
        self.contains(limited, exact)

    def test_compare_facet_area_with_spline_integral(self):
        s = cylinder()
        m = whole(s).tessellate(chord_tolerance=1.0)
        self.assertAlmostEqual(m.facet_area, np.sqrt(2.0))
        self.assertFalse(m.facet_areas.flags.writeable)
        interval = surface_area(s, subdivision="directional", area_tolerance=0.01, max_depth=12)
        lo, hi = interval.error_interval(m.facet_area)
        exact = np.pi / 2 - np.sqrt(2.0)
        self.assertTrue(0 < lo <= exact <= hi)
        self.assertEqual(interval.error_interval(np.pi / 2)[0], 0)
        with self.assertRaisesRegex(ValueError, "area"):
            interval.error_interval(np.nan)

    def test_facet_area_respects_joins_and_extreme_scales(self):
        meshes, joins = box()
        shell = assemble_shell(*meshes, joins=joins)
        self.assertAlmostEqual(shell.facet_area, 6)
        self.assertAlmostEqual(classify_solid(shell).facet_area, 6)
        self.assertIsNone(classify_solid(assemble_shell(meshes[0])).facet_area)
        # Slender triangles have finite area despite an overflowing edge.
        xyz = np.array([[-1e308, 0, 0], [1e308, 0, 0], [0, 1e-308, 0]])
        tri = replace(meshes[0], vertices=xyz, triangles=np.array([[0, 1, 2]]))
        self.assertAlmostEqual(tri.facet_area, 1.0)
        self.assertEqual(replace(tri, vertices=xyz * 0).facet_area, 0.0)
