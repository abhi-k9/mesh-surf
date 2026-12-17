"""Area magnification over a drag."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid

if __package__:
    pass
else:
    pass


class Checks(unittest.TestCase):
    def test_hull(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._motion_bounds import swept

        u, v, w = [Bounds(x[None], x[None]) for x in np.eye(3)]
        a, b, g = swept(u, v, w, w, expansion=True)
        self.assertGreaterEqual(g[0], np.sqrt(3))
        self.assertAlmostEqual(g[0], np.sqrt(3))
        self.assertAlmostEqual(a[0], 1)
        self.assertAlmostEqual(b[0], np.arctan(np.sqrt(2)))

    def test_growth(self):
        m = InfluenceField(grid(2), [2, 3]).plan_translation([0, 0, 1])
        r = m.check_motion(keep_regions=True, min_depth=1, max_depth=1)
        self.assertAlmostEqual(r.area_upper, np.sqrt(2))
        self.assertEqual(r.area_upper, max(x.area_upper for x in r.regions))
        self.assertEqual(m.scaled(0).check_motion().area_upper, 1)

    def test_compression(self):
        m = InfluenceField(grid(2), [2, 3]).plan_translation([-0.25, 0, 0])
        r = m.check_motion()
        self.assertAlmostEqual(r.area_lower, 0.75)
        self.assertAlmostEqual(r.area_upper, 1)

    def test_pole(self):
        if __package__:
            from .test_drag_index import nested
        else:
            from test_drag_index import nested
        s = nested(1)
        m = InfluenceField(s, [5]).plan_translation([0, 0, 1e-6])
        r = m.check_motion(
            allow_poles=True, split_profiles=True, keep_regions=True, tighten=True, max_depth=4
        )
        self.assertTrue(r.clear)
        self.assertLess(r.area_upper, 1.01)
        self.assertLess(r.regions_at(4, 1, 1)[0].area_upper, 1.00001)
        self.assertGreaterEqual(r.area_upper, 1)

    def test_panel(self):
        from mesh_surf import SplinePanel

        x, y = np.mgrid[0:4, 0:4]
        s = SplinePanel(np.stack((x, y, x * y / 10), axis=-1), weights=1 + 0.4 * (x + y))
        m = InfluenceField(s, [5]).plan_translation([0.01, -0.02, 0.01])
        r = m.check_motion(tighten=True)
        self.assertLess(r.area_upper, 1.2)
        self.assertLessEqual(r.area_upper, m.check_motion().area_upper)

    def test_contracting_coefficients(self):
        from mesh_surf._pole_normals import relative_bound

        u, v = np.mgrid[0:4, 0:4]
        h = np.stack((u, v, u * v / 20, np.ones_like(u)), axis=-1)
        d = h.copy()
        d[..., 0] *= -0.25
        d[..., 1:3] = 0
        flat = h.copy()
        flat[..., 2] = 0
        a, _, g = relative_bound(flat, d, None, expansion=True)
        self.assertAlmostEqual(a, 0.75)
        self.assertAlmostEqual(g, 1)

    def test_interior(self):
        from mesh_surf import plan_control_moves

        s = grid(2)
        m = plan_control_moves(
            s, {i: x * [0.8, -0.5, 0] for i, x in s.control_points.items()}, relative=True
        )
        r = m.check_motion(tighten=True)
        self.assertLess(r.area_upper, m.check_motion().area_upper)
        self.assertGreaterEqual(r.area_upper, 1.05625)
        self.assertLess(r.area_upper, 1.057)

    def test_weighted(self):
        from mesh_surf import SplinePanel

        u, v = np.mgrid[0:5, 0:5]
        s = SplinePanel(np.stack((u, v, u * v / 10), axis=-1), weights=1 + 0.01 * (u + v))
        m = InfluenceField(s, [6, 7, 12]).plan_translation([0.04, -0.1, 0.3])
        r = m.check_motion(keep_regions=True, min_depth=1, max_depth=1, tighten=True)
        for box in r.regions:
            a, b, c, d = box.bounds
            site = np.mgrid[a:b:5j, c:d:6j]
            base = s.frame(*site)
            jac = np.cross(base.du, base.dv)
            for t in (0.25, 0.6, 1):
                end = m.scaled(t).frame(*site)
                v = np.cross(end.du, end.dv)
                g = np.linalg.norm(v, axis=-1) / np.linalg.norm(jac, axis=-1)
                self.assertLessEqual(g.max(), box.area_upper)
                self.assertGreaterEqual(g.min(), box.area_lower)

    def test_unknown(self):
        r = InfluenceField(grid(), [7]).plan_translation([0.1, 0, 0]).check_motion(max_boxes=1)
        self.assertTrue(np.isposinf(r.area_upper))
        self.assertTrue(all(np.isposinf(x.area_upper) for x in r.issues))
