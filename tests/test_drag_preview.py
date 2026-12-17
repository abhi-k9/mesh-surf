"""Check geometry previews without mutating the original surface."""

import unittest

if __package__:
    from .test_drag_index import drag, grid, nested
else:
    from test_drag_index import drag, grid, nested


class DragIndexTests(unittest.TestCase):
    def test_cache_endpoint(self):
        from mesh_surf._motion import preview

        m = drag(grid())
        self.assertIs(preview(m), preview(m))
        self.assertIsNot(preview(m), preview(m.scaled(0.5)))
        m.apply()
        with self.assertRaises(ValueError):
            preview(m)

    def test_cache_displacement(self):
        from mesh_surf._motion import displacement

        m = drag(nested(), 6)
        m.offset_derivatives(4, 0.99, 0.99)
        a = displacement(m)
        m.position_bound()
        self.assertIs(a, displacement(m))
        m.apply()
        with self.assertRaises(ValueError):
            displacement(m)

    def test_point_only(self):
        import numpy as np

        m = drag(grid())
        x = m.point([0, 0.5], 0)
        self.assertEqual(x.shape, (2, 3))
        s = m._owner
        m.apply()
        np.testing.assert_equal(x, s.point([0, 0.5], 0))

    def test_pole_normal(self):
        import numpy as np

        m = drag(nested(), 6)
        sites = (4, [0.98, 1], 1)
        np.testing.assert_allclose(m.normal(*sites), m.frame(*sites).normal)

    def test_broadcast_offsets(self):
        import numpy as np

        m = drag(nested(), 6)
        t = np.array([0, 0.93, 0.98, 1])
        np.testing.assert_allclose(m.offset(4, t, 1), [m.offset_at(4, x, 1) for x in t], atol=1e-14)

    def test_preview_risk(self):
        import numpy as np

        s = nested()
        m = drag(s, 6)
        args = (4, [0.97, 1], 1)
        result = m.diagnostics(*args, offset=0.05)
        m.apply()
        np.testing.assert_allclose(
            result.offset_factors, s.diagnostics(*args, offset=0.05).offset_factors
        )
        self.assertFalse(result.regular[-1])

    def test_preview_region(self):
        s = grid(2)
        m = drag(s)
        r = m.check_region(reference_normal=[0, 0, 1])
        self.assertTrue(r.clear)
        m.apply()
        self.assertEqual(r, s.check_region(reference_normal=[0, 0, 1]))
        with self.assertRaisesRegex(ValueError, "stale"):
            m.check_region()

    def test_window_reuse(self):
        m = drag(nested(), 5)
        self.assertIs(m.affected_windows(), m.affected_windows())
        self.assertEqual(m.scaled(0).affected_windows(), ())
        m.apply()
        with self.assertRaises(ValueError):
            m.affected_windows()

    def test_many_scalar_offsets(self):
        import numpy as np

        from mesh_surf import plan_control_moves

        s = grid(9)
        m = plan_control_moves(s, {i: [0, 0, 0.1 * i] for i in s.control_points}, relative=True)
        for t in (0, 0.25, 0.5, 1):
            np.testing.assert_allclose(m.offset_at(t, t), m.offset(t, t))

    def test_isolate_scaled_previews(self):
        import numpy as np

        s = nested()
        m = drag(s, 6)
        args = (4, 0.992, 1)
        a = s.point(*args)
        p = m.point(*args)
        h = m.scaled(0.5)
        np.testing.assert_allclose(h.point(*args), (a + p) / 2)
        np.testing.assert_array_equal(a, s.point(*args))
        m.apply()
        for f in (h.point, h.normal, h.diagnostics, h.offset, h.derivatives):
            with self.assertRaisesRegex(ValueError, "stale"):
                f(*args)
