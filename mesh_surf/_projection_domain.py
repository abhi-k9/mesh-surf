"""Convex search domains in native spline cells, including both sides of knots."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ._arrangement import _cross
from ._lr import Cell
from ._mesh_bounds import _subnet
from ._spatial import _pieces, roots
from ._triangulate import triangulate


def _clip(triangle, cell):
    """Clip a CCW triangle against a knot rectangle and fan the convex result."""
    poly = triangle
    for axis in range(2):
        for sign, bound in zip((1, -1), cell.span(axis)):
            out = []
            for a, b in pairwise((*poly, poly[0])):
                x, y = sign * (a[axis] - bound), sign * (b[axis] - bound)
                if x >= 0:
                    out.append(a)
                if x < 0 < y or y < 0 < x:
                    # Use the same anchor on both banks of a shared edge.
                    p, q = (a, b) if a[axis] < b[axis] else (b, a)
                    t = (bound - p[axis]) / (q[axis] - p[axis])
                    v = p[1 - axis] + t * (q[1 - axis] - p[1 - axis])
                    out.append((bound, v) if axis == 0 else (v, bound))
            if len(out) < 3:
                return
            poly = out
    for a, b in pairwise(poly[1:]):
        if _cross(poly[0], a, b) > 0:
            yield poly[0], a, b


def _initial(piece):
    # Peeling ears from a nearly circular trim can leave a fan of long,
    # skinny triangles whose spatial boxes all overlap at the same vertex.
    # On strictly convex rings, halve the number of sides at each pass.
    ring = piece.outer[:-1]
    if (
        piece.holes
        or len(ring) <= 4
        or not all(
            _cross(ring[i - 1], p, ring[(i + 1) % len(ring)]) > 0 for i, p in enumerate(ring)
        )
    ):
        return triangulate(piece)
    triangles = []
    while len(ring) > 3:
        triangles.extend(
            (ring[i - 1], ring[i], ring[(i + 1) % len(ring)]) for i in range(1, len(ring), 2)
        )
        ring = ring[::2]
    if len(ring) == 3:
        triangles.append(tuple(ring))
    return triangles


def _wide(tangent):
    """Can two vectors in this interval make an angle of 90 degrees or more?"""
    a, b = tangent.lo, tangent.hi
    return np.minimum(np.minimum(a * a, b * b), a * b).sum() <= 0


def _cells(surface, args, depth, retain):
    """Spend extra starts where a tangent can turn back inside a single cell."""
    for root in roots(surface, args or None, derivative_widths=retain, frame=surface._origin):
        stack = [root]
        while stack:
            part = stack.pop()
            if depth is None:
                split = part.depth < 3 and (_wide(part.du) or _wide(part.dv))
            else:
                split = part.depth < depth
            if split and part.children:
                stack.extend(reversed(part.children))
            else:
                yield part


def _bounds(root, triangles):
    """Tighten each spatial box to the UV extent of the clipped triangle."""
    if len(triangles) <= 4:
        for _ in triangles:
            yield root.lower, root.upper
        return
    for start in range(0, len(triangles), 256):
        part = np.asarray(triangles[start : start + 256])
        cells = [Cell(u, s, v, t) for (u, v), (s, t) in zip(part.min(axis=1), part.max(axis=1))]
        nets = {
            k: np.stack([_subnet(net, root.cell, c) for c in cells]) for k, net in root.nets.items()
        }
        for piece in _pieces([root.source] * len(cells), np.array(cells), nets, root.depth):
            yield piece.lower, piece.upper


@dataclass
class Domain:
    """All XYZ samples, evaluations and boxes omit the source's world origin."""

    surface: object
    args: tuple
    regions: np.ndarray
    triangles: np.ndarray
    low: np.ndarray
    high: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    samples: np.ndarray
    xyz: np.ndarray
    blocks: tuple

    @property
    def chart(self):
        return self.args[0] if self.args else -1

    def point(self, uv):
        return self.surface._evaluate(*self.args, *uv.T, "++", 0, local=True)[0]

    def derivatives(self, rows, uv):
        """Approach each upper cell endpoint from its interior."""
        minus = uv == self.high[rows]
        if not minus.any():
            return self.surface._evaluate(*self.args, *uv.T, "++", 2, local=True)
        fields = np.empty((6, len(rows), 3))
        for code, side in enumerate(("++", "+-", "-+", "--")):
            mask = (2 * minus[:, 0] + minus[:, 1]) == code
            if mask.any():
                fields[:, mask] = self.surface._evaluate(
                    *self.args, *uv[mask].T, side, 2, local=True
                )
        return fields


def domains(view, depth, *, retain=False):
    """Group all retained regions by chart for batched native evaluations."""
    charts = {}
    for i, region in zip(view._keep, view.regions, strict=True):
        for piece in region.pieces:
            charts.setdefault(piece.chart, []).extend((i, t) for t in _initial(piece))
    for chart, tiles in sorted(charts.items()):
        args = () if chart is None else (chart,)
        triangles, regions, cells, boxes = [], [], [], []
        uv = np.array([t for _, t in tiles])
        lo, hi = uv.min(axis=1), uv.max(axis=1)
        blocks = []
        for root in _cells(view.surface, args, depth, retain):
            a, b, c, d = root.cell
            possible = (lo[:, 0] < b) & (hi[:, 0] > a) & (lo[:, 1] < d) & (hi[:, 1] > c)
            part = []
            for j in np.flatnonzero(possible):
                region, t = tiles[j]
                for clipped in _clip(t, root.cell):
                    part.append(clipped)
                    regions.append(region)
            if retain and part:
                blocks.append((root, np.arange(len(triangles), len(triangles) + len(part))))
            triangles.extend(part)
            cells.extend([root.cell] * len(part))
            boxes.extend(_bounds(root, part))
        if not triangles:
            raise ValueError("trim collapses at parameter precision")
        triangles = np.array(triangles)
        low, high = np.asarray(cells).reshape(-1, 2, 2).transpose(2, 0, 1)
        lower, upper = np.asarray(boxes).transpose(1, 0, 2)
        # Include corners explicitly even when the surface has a singular jet.
        center = triangles[:, 0] + (triangles[:, 1:] - triangles[:, :1]).sum(axis=1) / 3
        samples = np.concatenate((triangles, center[:, None]), axis=1)
        xyz = view.surface._evaluate(*args, *samples.transpose(2, 0, 1), "++", 0, local=True)[0]
        yield Domain(
            view.surface,
            args,
            np.array(regions),
            triangles,
            low,
            high,
            lower,
            upper,
            samples,
            xyz,
            tuple(blocks),
        )
