"""Cached selection response."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import nested
else:
    from test_drag_index import nested


class Checks(unittest.TestCase):
    def test_prepared(self):
        from unittest.mock import patch

        s = nested(3)
        field = InfluenceField(s, [2, 6])
        x = np.linspace(0.73, 0.96, 10)
        sites = field.translation_sites(4, x, 0.93)
        for d in ([0, 0.1, 0.2], [0.03, -0.02, 0.1]):
            expected = field.translation_response(4, x, 0.93, translation=d)
            with patch.object(field, "_response", side_effect=AssertionError):
                for a, b in zip(sites.response(d), expected, strict=True):
                    np.testing.assert_array_equal(a, b)
        field.plan_translation([0, 0, 0.02]).apply()
        self.assertTrue(sites.stale)
        with self.assertRaises(ValueError):
            sites.response([0, 0, 0])
