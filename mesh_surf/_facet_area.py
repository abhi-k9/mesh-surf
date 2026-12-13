"""Area of stored triangles, independent of the spline integral."""

from math import fsum, hypot

import numpy as np

from ._dyadic import lattice, normal


def _fallback(xyz):
    """Evaluate the cross product exactly before converting its half to floats."""
    points, scale = lattice(xyz.tolist())
    try:
        area = hypot(*(x / (2 * scale**2) for x in normal(points)))
    except OverflowError:
        return np.inf
    return area


def _areas(xyz):
    a, b, c = xyz.transpose(1, 0, 2)
    with np.errstate(all="ignore"):
        x, y = b - a, c - a
        # Power-of-two scaling keeps products in range without first
        # multiplying two potentially extreme lengths.
        p = np.frexp(abs(x).max(axis=1))[1]
        q = np.frexp(abs(y).max(axis=1))[1]
        u, v = np.ldexp(x, -p[:, None]), np.ldexp(y, -q[:, None])
        lengths = np.hypot.reduce(np.cross(u, v), axis=1)
        areas = np.ldexp(lengths, p + q - 1)
    for row in np.flatnonzero((lengths < 1e-6) | ~np.isfinite(areas)):
        areas[row] = _fallback(xyz[row])
    return areas


class FacetArea:
    """Measurements on the stored geometry, including any join shifts."""

    @property
    def facet_areas(self):
        """Read-only area per face, or None for a failed solid classification."""
        if self.triangles is None:
            return None
        values = np.empty(len(self.triangles))
        for start in range(0, len(values), 4096):
            rows = slice(start, start + 4096)
            values[rows] = _areas(self.vertices[self.triangles[rows]])
        values.setflags(write=False)
        return values

    @property
    def facet_area(self):
        """Total unsigned triangle area in squared model units."""
        values = self.facet_areas
        if values is None:
            return None
        try:
            return fsum(values)
        except OverflowError:
            return np.inf
