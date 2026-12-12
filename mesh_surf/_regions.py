"""Adaptive local checks for spline panels and connected charts."""

from dataclasses import dataclass
from operator import index

import numpy as np

from ._bounds import Bounds, passes
from ._detail import _ORDERS, _left
from ._diagnostics import _TOL, parameters
from ._fan import CORNERS
from ._lr import Cell
from ._mesh_bounds import _subnet, add_details, mesh_pieces
from ._patch import normal_field


@dataclass(frozen=True)
class RegionIssue:
    """A suspect rectangle and a reproducible one-sided sample when available."""

    bounds: Cell
    reason: str
    uv: tuple[float, float] | None
    side: str | None


@dataclass(frozen=True)
class RegionCheck:
    """Local differential checks only. Distant sheets may still intersect."""

    issues: tuple[RegionIssue, ...]
    boxes_checked: int

    @property
    def clear(self):
        """All boxes passed the numerical bounds without unresolved regions."""
        return not self.issues


def _children(boxes, nets):
    a, b, c, d = boxes.T
    u, v = a + (b - a) * 0.5, c + (d - c) * 0.5
    children = np.vstack(
        [np.column_stack(x) for x in ((a, u, c, v), (u, b, c, v), (a, u, v, d), (u, b, v, d))]
    )
    result = {}
    for key, net in nets.items():
        # Split the derivatives directly to avoid differencing tiny nets.
        for axis in (1, 2):
            m = _left(net.shape[axis] - 1, 0.5)
            pair = np.vstack((m, m[::-1, ::-1]))
            half = np.tensordot(pair, net, axes=(1, axis))
            net = np.concatenate([np.moveaxis(x, 0, axis) for x in np.split(half, 2)])
        result[key] = net
    # On a narrow translated knot span the nearest floating-point midpoint
    # can be far from a half split. Match the actual child coordinates.
    rounded = ((u - a) != (b - a) * 0.5) | ((v - c) != (d - c) * 0.5)
    for i in np.flatnonzero(rounded):
        root = Cell(*boxes[i])
        for j in range(i, len(children), len(boxes)):
            cell = Cell(*children[j])
            for key, net in nets.items():
                result[key][j] = _subnet(net[i], root, cell)
    return children, result


def _probes(boxes, query, offset, reference):
    """Record at most one witness per reason per box, with the inward side."""
    a, b, c, d = boxes.T
    found = np.zeros((3, len(boxes)), dtype=bool)
    issues = []
    for u, v, side in (
        (a, c, "++"),
        (b, c, "-+"),
        (b, d, "--"),
        (a, d, "+-"),
        (a + (b - a) * 0.5, c + (d - c) * 0.5, "++"),
    ):
        r = query(u, v, side=side, offset=offset, reference_normal=reference)
        flags = [
            ("singular", ~r.regular),
            ("orientation", r.alignment <= _TOL if reference is not None else False),
            ("offset", r.regular & r.offset_at_risk if offset else False),
        ]
        for k, (reason, flag) in enumerate(flags):
            for j in np.flatnonzero(flag & ~found[k]):
                issues.append(RegionIssue(Cell(*boxes[j]), reason, (u[j], v[j]), side))
                found[k, j] = True
    return found.any(axis=0), issues


def _hulls(fields):
    # A constant translation leaves derivatives invariant. Center each
    # homogeneous field before bounding to keep variations of the weights
    # from appearing as changes of position relative to the model origin.
    net = fields[0, 0]
    row = net[:, net.shape[1] // 2, net.shape[2] // 2]
    anchor = row[:, :3] / np.where(row[:, 3:] > 0, row[:, 3:], 1.0)

    # Enclose components in one fixed orthonormal frame per box. Align
    # the third axis with the approximate normal to reduce dependency.
    def tangent(key):
        t = fields[key].mean(axis=(1, 2))
        return t[:, :3] - anchor * t[:, 3:]

    a, b = tangent((1, 0)), tangent((0, 1))
    z, ok = normal_field(a, b)
    y, _ = normal_field(z, a)
    frame = np.stack((np.cross(y, z), y, z), axis=2)
    frame[~ok] = np.eye(3)
    hull = {}
    for key, source in fields.items():
        local = source.copy()
        local[..., :3] -= anchor[:, None, None, :] * local[..., 3:]
        local[..., :3] = local[..., :3] @ frame[:, None]
        hull[key] = Bounds(local.min(axis=(1, 2)), local.max(axis=(1, 2)))
    return hull, anchor, frame


def _scan(groups, query, offset, reference_normal, max_depth):
    try:
        depth = index(max_depth)
    except TypeError as exc:
        raise ValueError("max_depth must be a nonnegative integer") from exc
    if depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    offset, ref = parameters(offset, reference_normal)
    orders = _ORDERS if offset else _ORDERS[:3]
    issues = []
    count = 0
    for cells, nets, details in groups(orders):
        pending = [(np.asarray(cells, dtype=float), nets, 0)]
        while pending:
            boxes, fields, level = pending.pop()
            if len(boxes) > 512:
                pending.extend(
                    (boxes[i : i + 512], {k: v[i : i + 512] for k, v in fields.items()}, level)
                    for i in range(0, len(boxes), 512)
                )
                continue
            count += len(boxes)
            hull, anchor, frame = _hulls(fields)
            if details:
                add_details(hull, boxes, anchor, frame, *details)
            direction = ref @ frame if ref is not None else None
            remaining = np.flatnonzero(~passes(hull, offset, direction))
            if not len(remaining):
                continue
            # A few inconclusive boxes are cheaper to split than to sample.
            # Retain both sides of a knot by probing inward at the corners.
            if level == depth or len(remaining) >= 32 or (level == 0 and details):
                bad, seen = _probes(boxes[remaining], query, offset, ref)
                issues.extend(seen)
                remaining = remaining[~bad]
                if not len(remaining):
                    continue
            a, b, c, d = boxes[remaining].T
            u, v = a + (b - a) * 0.5, c + (d - c) * 0.5
            split = (level < depth) & (a < u) & (u < b) & (c < v) & (v < d)
            for cell in boxes[remaining[~split]]:
                issues.append(RegionIssue(Cell(*cell), "unresolved", None, None))
            take = remaining[split]
            if len(take):
                subset = {k: v[take] for k, v in fields.items()}
                pending.append((*_children(boxes[take], subset), level + 1))
    return RegionCheck(tuple(issues), count)


def check_panel(panel, offset, reference_normal, max_depth):
    def groups(orders):
        p, q = panel.degree
        for start in range(0, len(panel.cells), 512):
            cells = panel.cells[start : start + 512]
            parts = [panel._cell(k) for k in range(start, start + len(cells))]
            fields = {}
            for i, j in orders:
                if i > p or j > q:
                    fields[i, j] = np.zeros((len(cells), 1, 1, 4))
                else:
                    fields[i, j] = np.stack([x.derivative_net(i, j) for x in parts])
            yield cells, fields, None

    return _scan(groups, panel.diagnostics, offset, reference_normal, max_depth)


def check_chart(mesh, chart, offset, reference_normal, max_depth):
    def groups(orders):
        for k, corner in enumerate(CORNERS):
            key = (chart, k)
            cells, nets, changes = mesh_pieces(mesh, key, orders)
            details = (
                (changes, corner, mesh._regular.get(key), mesh.corner_rule == "g2")
                if changes
                else None
            )
            yield cells, nets, details

    def query(u, v, **kwargs):
        return mesh.diagnostics(chart, u, v, **kwargs)

    return _scan(groups, query, offset, reference_normal, max_depth)
