"""First-order evaluation on spline panels, connected charts and trims."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplinePanel,
    SurfaceFrame,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
)

if __package__:
    from .test_chart_batches import edited
    from .test_spatial import plane
    from .test_spline_mesh import cube
    from .test_sync import wall
    from .test_trim import whole
else:
    from test_chart_batches import edited
    from test_spatial import plane
    from test_spline_mesh import cube
    from test_sync import wall
    from test_trim import whole


class FrameTests(unittest.TestCase):
    def check(self, s, *args, side="++"):
        frame = s.frame(*args, side=side)
        self.assertIsInstance(frame, SurfaceFrame)
        jet = s.derivatives(*args, side=side)
        assert_allclose(frame.point, jet.point, atol=2e-13)
        assert_allclose(frame.du, jet.du, atol=2e-13)
        assert_allclose(frame.dv, jet.dv, atol=2e-13)
        assert_allclose(frame.normal, s.normal(*args, side=side), atol=2e-13)
        assert_allclose(np.linalg.norm(frame.normal, axis=-1), 1.0, atol=2e-13)
        return frame

    def test_broadcast_panel_and_large_translation(self):
        offset = 2.0**40
        s = plane([offset] * 3, [2, 0, 0], [1, 3, 0])
        uv = (np.linspace(0, 1, 7)[:, None], np.linspace(0, 1, 6))
        with patch.object(s, "_evaluate", wraps=s._evaluate) as evaluate:
            f = s.frame(*uv)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(f.point.shape, (7, 6, 3))
        self.check(s, *uv)
        assert_array_equal(f.du[0, 0], [2, 0, 0])
        assert_array_equal(f.dv[0, 0], [1, 3, 0])
        self.assertEqual(s.frame([], 0).du.shape, (0, 3))

    def test_singular_cubic_corner_keeps_native_tangents(self):
        for rule in ("cubic", "regular", "g2"):
            s = cube(corner_rule=rule)
            frame = self.check(s, 0, [0.0, 0.1, 1.0, 1.0, 0.0], [0.0, 0.25, 1.0, 0.0, 1.0])
            if rule == "cubic":
                for field in (frame.du, frame.dv):
                    assert_array_equal(field[[0, 2, 3, 4]], 0.0)
            else:
                self.assertTrue((np.linalg.norm(frame.du, axis=1) > 0).all())
            self.assertEqual(s.frame(0, 0, 0).point.shape, (3,))

    def test_edited_chart_one_sided_frame(self):
        s, _ = edited()
        with patch.object(s, "_evaluate", wraps=s._evaluate) as evaluate:
            s.frame(2, 0.53125, 0.5)
        self.assertEqual(evaluate.call_count, 1)
        a = self.check(s, 2, 0.53125, 0.5, side="-+")
        b = self.check(s, 2, 0.53125, 0.5)
        assert_allclose(a.point, b.point, atol=1e-13)
        self.assertGreater(np.linalg.norm(a.normal - b.normal), 0.001)
        self.check(whole(s), 2, 0.53125, 0.5, side="-+")
        self.assertEqual(s.frame(2, [], 0).normal.shape, (0, 3))

    def test_trim_membership_and_staleness(self):
        s = plane()
        r = surface_regions(s, intersection_graph(s, wall()))
        view = TrimmedSurface(s, r, keep=r.locate(0.2, 0.1))
        self.check(view, 0.2, 0.1)
        with self.assertRaisesRegex(ValueError, "outside"):
            view.frame(0.2, [0.1, 0.75])
        s.set_weight(0, 1.2)
        with self.assertRaisesRegex(ValueError, "stale"):
            view.frame(0.2, 0.1)

    def test_undefined_normal_and_invalid_side(self):
        s = SplinePanel([[[0, 0, 0], [0, 0, 0]], [[1, 0, 0], [1, 0, 0]]], degree=1)
        with self.assertRaisesRegex(ValueError, "undefined"):
            s.frame(0.2, 0.5)
        with self.assertRaises(ValueError):
            cube().frame(0, 0.0, 0.0, side="bad")
