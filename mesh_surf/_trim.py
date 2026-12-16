"""Restrict the native evaluator to the closure of selected surface regions."""

from collections import defaultdict
from itertools import pairwise
from operator import index

import numpy as np

from ._arrangement import EPS
from ._fan import CORNERS
from ._mesh import valid_id
from ._partition import SurfaceRegionReport
from ._tessellate import tessellate
from ._trace_domain import _across, _sites


def _segments(lines):
    edges = [(a, b) for line in lines for a, b in pairwise(line)]
    if not edges:
        return None
    (x, y), (u, v) = np.asarray(edges).transpose(1, 2, 0)
    return x, y, u, v, u - x, v - y


def _test(edges, u, v, eps, *, boundary):
    """Ray parity over all rings of a piece, or incidence on real boundary spans."""
    result = np.zeros(u.size, dtype=bool)
    if edges is None:
        return result
    x, y, s, t, dx, dy = edges
    slack = eps * np.maximum(abs(dx), abs(dy))
    # Bound the size of the site-by-segment temporaries on dense sample grids.
    step = max(1, 65536 // len(x))
    for i in range(0, u.size, step):
        a, b = u[i : i + step, None], v[i : i + step, None]
        cross = dx * (b - y) - dy * (a - x)
        on = (
            (abs(cross) <= slack)
            & (a >= np.minimum(x, s) - eps)
            & (a <= np.maximum(x, s) + eps)
            & (b >= np.minimum(y, t) - eps)
            & (b <= np.maximum(y, t) + eps)
        )
        hit = on.any(axis=1)
        if not boundary:
            crosses = ((y > b) != (t > b)) & ((cross > 0) == (dy > 0))
            hit |= np.count_nonzero(crosses, axis=1) % 2 == 1
        result[i : i + step] = hit
    return result


class TrimmedSurface:
    """A read-only restriction of a SplinePanel or SplineMesh.

    Pass a report from surface_regions and one region index or an iterable
    of indices to keep. All parameter queries use (u, v) on a panel and
    (chart, u, v) on a mesh. Boundary points belong to both banks of a cut.
    Rebuild after editing either input to the intersection graph.
    """

    def __init__(self, surface, report, *, keep):
        if not isinstance(report, SurfaceRegionReport):
            raise TypeError("expected a SurfaceRegionReport")
        if report.issues or not report.regions:
            raise ValueError("trimming needs a nonempty partition without issues")
        if not report._sources or any(r.stale for r in report._sources):
            raise ValueError("stale or untracked partition, recompute the graph and regions")
        if report._sources[0] is not getattr(surface, "_revision", None):
            raise ValueError("partition belongs to a different surface")
        try:
            items = (index(keep),)
        except TypeError:
            try:
                items = iter(keep)
            except TypeError as exc:
                raise ValueError("keep must be a region index or iterable of indices") from exc
        self._keep = tuple(dict.fromkeys(valid_id(i, len(report.regions), "region") for i in items))
        if not self._keep:
            raise ValueError("select at least one region")
        self._surface, self._report = surface, report
        self._pieces = defaultdict(list)
        lines = defaultdict(list)
        for region in self.regions:
            for p in region.pieces:
                eps = EPS * min(max(c) - min(c) for c in zip(*p.outer))
                self._pieces[p.chart].append((_segments((p.outer, *p.holes)), eps))
            for loop in region.loops:
                for span in loop.spans:
                    lines[span.chart].append(span.uv)
        self._boundary = {c: _segments(rings) for c, rings in lines.items()}
        self._eps = EPS
        if not report._seams:
            a, b, c, d = surface.domain
            self._eps *= min(b - a, d - c)

    @property
    def surface(self):
        return self._surface

    @property
    def regions(self):
        return tuple(self._report.regions[i] for i in self._keep)

    @property
    def stale(self):
        return any(r.stale for r in self._report._sources)

    def _check(self):
        if self.stale:
            raise ValueError("stale trim, recompute the graph and regions after editing")

    def _mask(self, args, boundary):
        self._check()
        if self._report._seams:
            chart, u, v = args
            chart = valid_id(chart, len(self._report._seams), "chart")
        else:
            u, v = args
            chart = None
        u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        shape = u.shape
        u, v = u.ravel(), v.ravel()
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise ValueError("expected finite parameters")

        def test(c, x, y):
            if boundary:
                return _test(self._boundary.get(c), x, y, self._eps, boundary=True)
            mask = np.zeros(x.size, dtype=bool)
            for edges, eps in self._pieces.get(c, ()):
                mask |= _test(edges, x, y, eps, boundary=False)
            return mask

        a, b, c, d = self.surface.domain if chart is None else (0, 1, 0, 1)
        valid = (a <= u) & (u <= b) & (c <= v) & (v <= d)
        inside = np.zeros(u.size, dtype=bool)
        inside[valid] = test(chart, u[valid], v[valid])
        if chart is not None:
            # A selected region can meet this chart only along a cut or at
            # one corner. Follow actual seam topology, including creased edges.
            for k, (link, d) in enumerate(zip(self._report._seams[chart], (v, 1 - u, 1 - v, u))):
                if link:
                    rows = np.flatnonzero((d == 0) & valid & ~inside)
                    if rows.size:
                        other, uv = _across(self.surface._topology, chart, k, u[rows], v[rows])
                        inside[rows] = test(other, *np.broadcast_arrays(*uv))
            for x, y in CORNERS:
                rows = (u == x) & (v == y) & ~inside
                if rows.any():
                    for other, uv in _sites(self.surface, chart, x, y, True):
                        if other != chart and test(other, *np.array(uv)[:, None])[0]:
                            inside[rows] = True
                            break
        return inside.reshape(shape) if shape else bool(inside[0])

    def contains(self, *args):
        """Closed-set membership as a scalar bool or broadcast mask."""
        return self._mask(args, False)

    def on_boundary(self, *args):
        """Test natural boundaries and cuts, excluding uncut internal seams."""
        return self._mask(args, True)

    def _eval(self, method, args, side, **options):
        if not np.all(self.contains(*args)):
            raise ValueError("sample outside the selected regions")
        return method(*args, side=side, **options)

    def point(self, *args, side="++"):
        return self._eval(self.surface.point, args, side)

    def basis(self, *args, side="++"):
        return self._eval(self.surface.basis, args, side)

    def basis_derivatives(self, *args, side="++"):
        """One-sided source influences at a site retained by this trim."""
        return self._eval(self.surface.basis_derivatives, args, side)

    def derivatives(self, *args, side="++"):
        return self._eval(self.surface.derivatives, args, side)

    def frame(self, *args, side="++"):
        """Evaluate position, native tangents and unit normal on the selected regions."""
        return self._eval(self.surface.frame, args, side)

    def tangent_frame(self, *args, side="++"):
        """Return oriented tangents on the retained regions, including cubic poles."""
        return self._eval(self.surface.tangent_frame, args, side)

    def normal(self, *args, side="++"):
        return self._eval(self.surface.normal, args, side)

    def shape_operator(self, *args, side="++"):
        return self._eval(self.surface.shape_operator, args, side)

    def principal_curvatures(self, *args, side="++"):
        return self._eval(self.surface.principal_curvatures, args, side)

    def diagnostics(self, *args, side="++", offset=0.0, reference_normal=None):
        return self._eval(
            self.surface.diagnostics, args, side, offset=offset, reference_normal=reference_normal
        )

    def tessellate(
        self,
        *,
        chord_tolerance=1e-3,
        max_depth=10,
        max_triangles=200000,
        bounded=False,
        normals=False,
        conform_creases=False,
        normal_tolerance=None,
        bound_normals=False,
        allow_poles=False,
    ):
        """Refine selected UV polygons by model-space interpolation error.

        The default tests sampled residuals against stored triangles. With
        bounded=True, also require a numerical upper bound on the error over
        each entire UV triangle. This does not bound the original cut or
        certify floating-point arithmetic. Check truncated and reason.
        normals=True adds analytic unit normals per corner to complete
        meshes. An undefined corner normal raises ValueError.
        normal_tolerance sets a sampled angular limit in radians and
        enables both corner normals and crease constraints. With
        bound_normals=True also require a numerical angular enclosure.
        With allow_poles=True use limiting normal bounds at cubic poles.
        conform_creases=True inserts C0 knot segments before refinement.
        """
        self._check()
        return tessellate(
            self.surface,
            zip(self._keep, self.regions),
            chord_tolerance,
            max_depth,
            max_triangles,
            bounded=bounded,
            normals=normals,
            conform_creases=conform_creases,
            normal_tolerance=normal_tolerance,
            bound_normals=bound_normals,
            allow_poles=allow_poles,
        )
