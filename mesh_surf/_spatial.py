"""Query-local spatial boxes and first derivative cones on live spline pieces."""

from dataclasses import dataclass
from functools import cached_property
from operator import index
from types import SimpleNamespace

import numpy as np

from ._bounds import Bounds
from ._detail import _ORDERS
from ._fan import CORNERS
from ._lr import Cell
from ._mesh import valid_id
from ._mesh_bounds import _subnet, add_details, mesh_pieces, pole_subnet
from ._pole import corner_polynomial, generators, iter_profile_cells, polynomial
from ._regions import _children
from .panel import SplinePanel
from .spline_mesh import SplineMesh

_EPS = 256 * np.finfo(float).eps


@dataclass(frozen=True)
class SurfaceBox:
    """One closed parameter rectangle and its model-space bounding box."""

    chart: int | None
    bounds: Cell
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]


def count(value, name):
    try:
        n = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if n < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return n


@dataclass(frozen=True)
class _Source:
    surface: object
    chart: int | None
    origin: np.ndarray
    weight_floor: float
    scale: np.ndarray
    details: tuple | None = None
    pole: tuple | None = None


def projection(lo, hi, n, origin):
    """Support interval of a set of coefficient boxes in a fixed direction."""
    p = (lo - origin) * n
    q = (hi - origin) * n
    return np.minimum(p, q).sum(axis=1).min(), np.maximum(p, q).sum(axis=1).max()


class Piece:
    """Spatial support and subdivision data. Never cached on the editable cage."""

    def __init__(self, source, cell, nets, lo, hi, du, dv, depth, widths, scales):
        self.source = source
        self.cell = cell
        self.nets = nets
        self.depth = depth
        self.lo, self.hi = lo, hi
        self.lower, self.upper = lo.min(axis=0), hi.max(axis=0)
        self.size = np.max(self.upper - self.lower)
        self.du, self.dv = du, dv
        self.widths = widths
        self.scales = scales

    def box(self, frame=None):
        """Restore a query box to world coordinates, rounding outwards."""
        lo, hi = self.lower, self.upper
        if frame is not None:
            lo = np.nextafter(lo + frame, -np.inf)
            hi = np.nextafter(hi + frame, np.inf)
        return SurfaceBox(
            self.source.chart,
            self.cell,
            tuple(map(float, lo)),
            tuple(map(float, hi)),
        )

    @cached_property
    def children(self):
        # A repeated endpoint cannot support another interior UV sample.
        a, b, c, d = self.cell
        if not (a < a + (b - a) * 0.5 < b and c < c + (d - c) * 0.5 < d):
            return ()
        boxes, nets = _children(np.array([self.cell]), {k: v[None] for k, v in self.nets.items()})
        return _pieces([self.source] * 4, boxes, nets, self.depth + 1)

    @cached_property
    def polynomial(self):
        return polynomial(self.nets[0, 0], self.cell, self.source.details)

    def direction_on(self, cell):
        """A translation of the polynomial for direction-only tests."""
        if self.source.pole is not None:
            base, corner = self.source.pole
            net = corner_polynomial(base, cell, corner, self.source.details)
            if net is not None:
                return net
        if cell == self.cell:
            return self.polynomial
        local = pole_subnet(self.nets[0, 0], self.cell, cell)
        return polynomial(local, cell, self.source.details)

    @cached_property
    def direction_net(self):
        return self.direction_on(self.cell)

    @cached_property
    def direction_parts(self):
        """A full polynomial cover for monotone paths through compact spans."""
        if self.direction_net is not None:
            return ((self.cell, self.direction_net),)
        details = self.source.details
        if not details or self.nets[0, 0].shape != (4, 4, 4):
            return ()
        parts = []
        for cell in iter_profile_cells(self.cell, details):
            if len(parts) >= 64:
                # Allow normal spatial subdivision to take over.
                return ()
            net = self.direction_on(cell)
            if net is None:
                return ()
            parts.append((cell, net))
        return tuple(parts)

    def paired_parts(self, other):
        """Match two complete directional covers using common profile cuts."""
        a, b = self.direction_parts, other.direction_parts
        if not a or not b:
            return ()
        if len(a) == len(b) and all(x[0] == y[0] for x, y in zip(a, b, strict=True)):
            return tuple((cell, p, q) for (cell, p), (_, q) in zip(a, b, strict=True))
        pieces = []
        for cell in iter_profile_cells(self.cell, self.source.details, other.source.details):
            if len(pieces) >= 64:
                return ()
            p, q = self.direction_on(cell), other.direction_on(cell)
            if p is None or q is None:
                return ()
            pieces.append((cell, p, q))
        return tuple(pieces)

    @cached_property
    def chord_cone(self):
        """Sharper directional enclosures for polynomial homogeneous cells."""
        if not self.direction_parts:
            return self

        def cone(axis, fallback):
            sets = []
            for _, net in self.direction_parts:
                rays = generators(net, axis)
                if rays is None:
                    return fallback
                sets.append(rays)
            if len(sets) == 1:
                return Bounds(*sets[0])
            return Bounds(*(np.vstack(cols) for cols in zip(*sets, strict=True)))

        return SimpleNamespace(
            source=self.source, cell=self.cell, du=cone(0, self.du), dv=cone(1, self.dv)
        )

    @cached_property
    def variation(self):
        return tuple(float(np.max(t.hi - t.lo)) for t in (self.du, self.dv))

    @cached_property
    def isolation_children(self):
        """Focus subdivision on varying tangents. Keep symmetric roots inside."""
        spans = []
        for axis in range(2):
            a, b = self.cell.span(axis)
            # A center cut puts every symmetry-axis root on two boundaries.
            # A slightly asymmetric split reduces these repeated events.
            x = a + (b - a) * (15 / 32)
            if self.variation[axis] > 8 * _EPS and a < x < b:
                spans.append(((a, x), (x, b)))
            else:
                spans.append(((a, b),))
        cells = [Cell(*u, *v) for u in spans[0] for v in spans[1]]
        if len(cells) == 1:
            return ()
        nets = {
            k: np.stack([_subnet(net, self.cell, c) for c in cells]) for k, net in self.nets.items()
        }
        return _pieces([self.source] * len(cells), np.array(cells), nets, self.depth + 1)

    @cached_property
    def normal(self):
        a, b = (x.lo + x.hi for x in (self.du, self.dv))
        n = np.cross(a, b)
        length = np.hypot.reduce(n)
        return n / length if length > 0 else None

    def projection(self, n, origin):
        """Support interval in a fixed direction, relative to a common origin."""
        return projection(self.lo, self.hi, n, origin)


def _pieces(sources, boxes, nets, depth, *, derivative_widths=False):
    """Enclose each homogeneous coefficient plus its point-dependent detail.

    The same displacement can be added to every Bernstein coefficient
    because the basis sums to one. When any resulting weight interval
    reaches zero, bound the full homogeneous sum before dividing.
    """
    n = len(boxes)
    h = nets[0, 0].reshape(n, -1, 4)
    w = h[:, :, 3:]
    ref = h[:, 0, :3] / np.where(w[:, 0] > 0, w[:, 0], 1.0)
    local = h[:, :, :3] - ref[:, None] * w
    zero = np.zeros((n, 4))
    delta = dict.fromkeys(nets, Bounds(zero, zero))
    details = sources[0].details
    if details:
        add_details(delta, boxes, ref, np.broadcast_to(np.eye(3), (n, 3, 3)), *details)
    extra = delta[0, 0][:, None]
    numerator = extra[:, :, :3] + local
    weight = extra[:, :, 3:] + w
    positive = weight.lo.min(axis=(1, 2)) > 0
    if not np.all(positive):
        for values in (numerator, weight):
            values.lo[~positive] = values.lo[~positive].min(axis=1, keepdims=True)
            values.hi[~positive] = values.hi[~positive].max(axis=1, keepdims=True)
        floor = np.array([s.weight_floor for s in sources])[:, None, None]
        weight.lo[~positive] = np.maximum(weight.lo[~positive], floor[~positive])
    position = numerator / weight
    point = Bounds(position.lo.min(axis=1), position.hi.max(axis=1))

    # Tangent numerators differ from the true tangents by the positive
    # factor w. Normalize each cone with a single positive scalar.
    widths = []
    scales = []
    if derivative_widths:
        denominator = Bounds(weight.lo.min(axis=1), weight.hi.max(axis=1))

    def tangent(ij):
        f = nets[ij].reshape(n, -1, 4)
        xyz = f[:, :, :3] - ref[:, None] * f[:, :, 3:]
        dw = f[:, :, 3:]
        part = delta[ij]
        x = Bounds(xyz.min(axis=1), xyz.max(axis=1)) + part[:, :3]
        y = Bounds(dw.min(axis=1), dw.max(axis=1)) + part[:, 3:]
        t = x - point * y
        if derivative_widths:
            # Absolute derivative ranges for enclosing the error of linear
            # interpolation on a UV triangle, before normalizing the cones.
            with np.errstate(over="ignore", invalid="ignore"):
                partial = t / denominator
                widths.append(partial.hi - partial.lo + _EPS * partial.max_abs())
        scale = t.max_abs().max(axis=1, keepdims=True)
        scales.append(scale[:, 0])
        t = t / np.where(scale > 0, scale, 1.0)
        return Bounds(t.lo - _EPS, t.hi + _EPS)

    du, dv = tangent((1, 0)), tangent((0, 1))
    widths = np.stack(widths, axis=1) if widths else [None] * n
    origin = np.array([s.origin for s in sources]) + ref
    margin = _EPS * (np.array([s.scale for s in sources]) + np.abs(origin) + point.max_abs())
    lo = np.nextafter(position.lo + (origin - margin)[:, None], -np.inf)
    hi = np.nextafter(position.hi + (origin + margin)[:, None], np.inf)
    if not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)):
        raise ValueError("surface bounds exceed floating-point range")
    return tuple(
        Piece(
            sources[i],
            Cell(*map(float, b)),
            {k: v[i] for k, v in nets.items()},
            lo[i],
            hi[i],
            du[i],
            dv[i],
            depth[i] if isinstance(depth, np.ndarray) else depth,
            widths[i],
            (scales[0][i], scales[1][i]),
        )
        for i, b in enumerate(boxes)
    )


def selection(surface, charts):
    """Validate a mesh chart selection, preserving the caller's order."""
    if not isinstance(surface, (SplineMesh, SplinePanel)):
        raise TypeError("expected a SplinePanel or SplineMesh")
    if charts is None:
        return None
    if not isinstance(surface, SplineMesh):
        raise TypeError("chart selection only applies to SplineMesh")
    size = len(surface._topology.faces)
    chosen = dict.fromkeys(valid_id(c, size, "chart") for c in charts)
    if not chosen:
        raise ValueError("select at least one chart")
    return chosen


def common_frame(first, second):
    """Remove the common translation on each axis, independent of input order.

    Pick the endpoint nearest zero, or zero for origins of opposite signs.
    This keeps small coordinates small and avoids averaging huge origins.
    """
    a, b = first._origin, second._origin
    return np.clip(np.zeros(3), np.minimum(a, b), np.maximum(a, b))


def cage_bounds(surface, frame=0.0):
    """Cheap outer bounds from the live positive rational control basis."""
    # Evaluation views share revisions with the source, but install
    # distinct homogeneous mappings. Never reuse their source extrema.
    saved = getattr(surface, "_control_extrema", None)
    if saved is None or saved[0] is not surface._revision or saved[1] is not surface._values:
        saved = surface._revision, surface._values, _extrema(surface._values.values())
        surface._control_extrema = saved
    return _translate_bounds(*saved[2], surface._origin - frame)


def control_bounds(values, origin):
    """Outward hull for any nonempty subset of homogeneous controls."""
    return _translate_bounds(*_extrema(values), origin)


def _extrema(values):
    h = np.asarray(list(values))
    xyz = h[:, :3] / h[:, 3:]
    return xyz.min(axis=0), xyz.max(axis=0)


def _translate_bounds(low, high, origin):
    margin = _EPS * (np.abs(origin) + np.maximum(abs(low), abs(high)))
    return Bounds(
        np.nextafter(origin + low - margin, -np.inf),
        np.nextafter(origin + high + margin, np.inf),
    )


def _groups(
    surface,
    charts,
    second_order,
    frame,
    *,
    panel_ids=None,
    overlay=None,
    support=None,
):
    """Snapshot the current cell nets, local knots and active handle changes."""
    origin = surface._origin - frame
    orders = _ORDERS if second_order else _ORDERS[:3]
    if isinstance(surface, SplinePanel):
        ids = range(len(surface.cells)) if panel_ids is None else panel_ids
        for i in ids:
            box = surface.cells[i]
            cell = surface._cell(i)
            p, q = surface.degree
            nets = {
                (i, j): cell.derivative_net(i, j)[None]
                if i <= p and j <= q
                else np.zeros((1, 1, 1, 4))
                for i, j in orders
            }
            scale = (
                np.abs(origin)
                + np.abs(cell.origin)
                + np.max(np.abs(cell.net[..., :3] / cell.net[..., 3:]), axis=(0, 1))
            )
            source = _Source(surface, None, origin + cell.origin, cell.net[..., 3].min(), scale)
            yield source, [box], nets
    else:
        size = len(surface._topology.faces)
        chosen = range(size) if charts is None else charts
        for chart in chosen:
            for k, corner in enumerate(CORNERS):
                key = chart, k
                if support is not None and key not in support.sectors:
                    continue
                cells, nets, changes = mesh_pieces(surface, key, orders, overlay, support=support)
                ids = set(surface._cells[key][0])
                for detail in surface._in_cell.get(key, ()):
                    ids.update(detail.handles)
                h = np.array([surface._values[i] for i in ids])
                scale = np.max(np.abs(h[:, :3] / h[:, 3:]), axis=0) + np.abs(origin)
                details = (
                    (changes, corner, surface._regular.get(key), surface.corner_rule == "g2")
                    if changes
                    else None
                )
                pole = (surface._net(key)[0, 0], corner) if key in surface._singular else None
                source = _Source(surface, chart, origin, h[:, 3].min(), scale, details, pole)
                yield source, cells, nets


def roots(
    surface,
    charts=None,
    *,
    second_order=False,
    derivative_widths=False,
    frame=0.0,
    overlay=None,
    panel_ids=None,
    support=None,
):
    """Enclose all cells relative to a fixed world origin for the query."""
    batch = []

    def unpack():
        cells = np.array([b for _, boxes, _ in batch for b in boxes])
        sources = [s for s, boxes, _ in batch for _ in boxes]
        nets = {k: np.concatenate([g[k] for _, _, g in batch]) for k in batch[0][2]}
        return _pieces(sources, cells, nets, 0, derivative_widths=derivative_widths)

    for source, cells, nets in _groups(
        surface, charts, second_order, frame, overlay=overlay, panel_ids=panel_ids, support=support
    ):
        if batch and (
            source.details
            or len(batch) >= 256
            or batch[0][2][0, 0].shape[1:] != nets[0, 0].shape[1:]
        ):
            yield from unpack()
            batch.clear()
        if source.details:
            yield from _pieces(
                [source] * len(cells), np.array(cells), nets, 0, derivative_widths=derivative_widths
            )
        else:
            batch.append((source, cells, nets))
    if batch:
        yield from unpack()


def spatial_bounds(surface, *, charts=None, depth=0):
    """Return model-space boxes for the edited surface, one per UV region.

    Select a sequence of chart IDs for a mesh. Each optional extra split
    quarters every splittable region. The returned boxes are snapshots.
    """
    depth = count(depth, "depth")
    boxes = []
    for part in roots(surface, selection(surface, charts)):
        stack = [part]
        while stack:
            node = stack.pop()
            if node.depth < depth and node.children:
                stack.extend(reversed(node.children))
            else:
                boxes.append(node.box())
    return tuple(boxes)
