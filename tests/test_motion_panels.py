"""Degree-aware motion checks."""

import unittest

import numpy as np

from mesh_surf import InfluenceField, SplinePanel

if __package__:
    pass
else:
    pass


class Checks(unittest.TestCase):
    def test_degrees(self):
        from mesh_surf._pole_normals import relative_bound

        for p, q in ((1, 1), (2, 3), (4, 1), (5, 5)):
            u, v = np.mgrid[0 : p + 1, 0 : q + 1]
            h = np.stack((u, v, u * 0, np.ones_like(u)), axis=-1).astype(float)
            d = h.copy()
            d[..., :3] *= 0.1
            a, b, c = relative_bound(h, d, None, expansion=True)
            self.assertAlmostEqual(a, 1)
            self.assertAlmostEqual(b, 0)
            self.assertAlmostEqual(c, 1.21)
            if p != 3:
                self.assertIsNone(relative_bound(h, d, (1, 1)))

    def test_anisotropic(self):
        for p, q in ((1, 3), (2, 2), (4, 3), (5, 1)):
            u, v = np.mgrid[0 : p + 1, 0 : q + 1]
            s = SplinePanel(
                np.stack((u, v, u * v * 0.03), axis=-1), degree=(p, q), weights=1 + 0.4 * (u + v)
            )
            m = InfluenceField(s, [1]).plan_translation([0, 0, 1e-5])
            r = m.check_motion(tighten=True, max_area_ratio=1.01)
            self.assertTrue(r.clear, (p, q, r))

    def test_large_layout(self):
        u, v = np.mgrid[0:14, 0:13]
        s = SplinePanel(np.stack((u, v, 0 * u), axis=-1), degree=1)
        m = InfluenceField(s, s.control_points).plan_translation([0, 0, 0.5])
        r = m.check_motion(tighten=True)
        self.assertEqual(r.boxes_checked, 156)
        self.assertTrue(r.clear)

    def test_children(self):
        from unittest.mock import patch

        from mesh_surf._pole_normals import relative_bound

        u, v = np.mgrid[0:4, 0:4]
        s = SplinePanel(np.stack((u, v, 0 * u), axis=-1), degree=2)
        m = InfluenceField(s, [5]).plan_translation([0, 0, 0.1])
        with patch("mesh_surf._motion_bounds.relative_bound", wraps=relative_bound) as f:
            r = m.check_motion(min_depth=2, max_depth=2, tighten=True)
        self.assertEqual(f.call_count, r.boxes_checked)
        self.assertTrue(r.clear)

    def test_high(self):
        from unittest.mock import patch

        u, v = np.mgrid[0:7, 0:4]
        s = SplinePanel(np.stack((u, v, u * v * 0.01), axis=-1), degree=(6, 3))
        m = InfluenceField(s, [5]).plan_translation([0, 0, 0.001])
        with patch("mesh_surf._motion_bounds.relative_bound", side_effect=AssertionError):
            r = m.check_motion(tighten=True)
        self.assertTrue(r.clear)

    def test_tangents(self):
        from mesh_surf._motion_bounds import _panel_tangents, _tangents, native_cells

        u, v = np.mgrid[0:15, 0:15]
        s = SplinePanel(np.stack((u, v, 0.01 * u * v), axis=-1), degree=2)
        groups = native_cells(s, None, s._origin, second_order=False)[-1]
        ids = np.array([135, 0, 128, 135, 1])
        boxes = np.concatenate([x[0] for x in groups])[ids]
        boxes[:, 1] = boxes[:, :2].mean(axis=1)
        a = _tangents(groups, boxes[:, ::2], boxes[:, 1::2])
        b = _panel_tangents(groups, ids, boxes)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x.lo, y.lo, atol=1e-12)
            np.testing.assert_allclose(x.hi, y.hi, atol=1e-12)

    def test_direct(self):
        from unittest.mock import patch

        u, v = np.mgrid[0:4, 0:5]
        s = SplinePanel(np.stack((u, v, 0 * v), axis=-1), degree=2)
        m = InfluenceField(s, [7]).plan_translation([0, 0, 0.01])
        with patch("mesh_surf._motion_bounds.overlaps", side_effect=AssertionError):
            self.assertTrue(m.check_motion(min_depth=1, max_depth=1).clear)

    def test_refined(self):
        u, v = np.mgrid[0:6, 0:6]
        s = SplinePanel(np.stack((u, v, 0.1 * u * v), axis=-1), degree=2, weights=1 + 0.01 * u * v)
        ids = s.edit_segment("u", 0.375, 0.25, 1, continuity=0).created
        m = InfluenceField(s, ids[::2]).plan_translation([0.001, 0.001, 0.01])
        r = m.check_motion(keep_regions=True, min_depth=1, max_depth=1, tighten=True)
        self.assertTrue(r.clear)
        for box in r.regions:
            a, b, c, d = box.bounds
            g = m.area_ratio([a, b], (c + d) / 2, side="++")
            self.assertLessEqual(g[0], box.area_upper)
            self.assertLessEqual(m.area_ratio(b, (c + d) / 2, side="-+"), box.area_upper)
