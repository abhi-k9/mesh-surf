"""Rational control group response on panels and connected cages."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid, nested
else:
    from test_drag_index import grid, nested


class DragIndexTests(unittest.TestCase):
    def test_values(self):
        for s, site, h in [(grid(), (), 1), (nested(), (4,), 6)]:
            field = InfluenceField(s, [h, h])
            t = np.linspace(0, 1, 65)
            np.testing.assert_allclose(
                field.value(*site, t, t),
                [s.basis(*site, x, x).get(h, 0) for x in t],
                rtol=0,
                atol=1e-14,
            )
            np.testing.assert_allclose(InfluenceField(s, s.control_points).value(*site, t, t), 1)
            np.testing.assert_array_equal(InfluenceField(s, []).value(*site, t, t), 0)
