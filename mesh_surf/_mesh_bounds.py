"""Extract homogeneous fields and enclose nonpolynomial detail on a chart."""

import numpy as np

from ._bounds import Bounds
from ._corner import add_transformed, detail_coordinates, elevation
from ._detail import _left, _profile
from ._fan import CORNERS, restrict
from ._lr import Cell


def _restriction(degree, a, b):
    """Restrict Bernstein control rows to [a,b] by splitting twice."""
    return _left(degree, 1 - a / b)[::-1, ::-1] @ _left(degree, b)


def _subnet(net, root, cell):
    if root == cell:
        return net
    transforms = []
    for axis in (0, 1):
        x, y = root.span(axis)
        a, b = cell.span(axis)
        transforms.append(_restriction(net.shape[axis] - 1, (a - x) / (y - x), (b - x) / (y - x)))
    return restrict(net, *transforms)


def pole_subnet(net, root, cell):
    """Preserve an exactly repeated corner block through cubic restriction."""
    out = _subnet(net, root, cell)
    if root == cell or net.shape != (4, 4, 4):
        return out
    for x, y in CORNERS:
        if cell[x] == x and cell[2 + y] == y:
            ix = (slice(-2, None) if x else slice(2), slice(-2, None) if y else slice(2))
            value = net[-x, -y]
            # These four controls mix only among themselves. Check the
            # parent exactly, never infer repetition from a small gap.
            if np.all(net[ix] == value):
                out[ix] = value
    return out


def _quarters(cell):
    a, b, c, d = cell
    x, y = a + (b - a) / 2, c + (d - c) / 2
    for lo, hi in ((a, x), (x, b)):
        for start, end in ((c, y), (y, d)):
            yield Cell(lo, hi, start, end)


def _contains(outer, inner):
    return (
        outer.u0 <= inner.u0
        and inner.u1 <= outer.u1
        and outer.v0 <= inner.v0
        and inner.v1 <= outer.v1
    )


def _pieces(root, lr, changes):
    # The LR mesh retains the initial half-chart boundaries. Inside its
    # support the corner coordinate correction is identically zero.
    if lr is None:
        boxes = [(root, None)]
    else:
        center = Cell(0.25, 0.75, 0.25, 0.75)
        boxes = [(q, None) for q in _quarters(root) if not _contains(center, q)]
        boxes += [(c, i) for i, c in enumerate(lr.layout.mesh.cells) if _contains(root, c)]
    # Put probes near a tiny edited profile even if no regular grid point
    # lands in its transition. Only the rectangle at the anchor is split.
    depths = {}
    for window, level, _ in changes:
        if level:
            depths[window.anchor] = max(depths.get(window.anchor, 0), level)
    for (u, v), level in depths.items():
        size = 0.25 * 4.0 ** (-level)
        for i, (c, idx) in enumerate(boxes):
            if idx is None and u in c[:2] and v in c[2:]:
                boxes.pop(i)
                while c.u1 - c.u0 > size:
                    children = list(_quarters(c))
                    c = next(q for q in children if u in q[:2] and v in q[2:])
                    children.remove(c)
                    boxes.extend((q, None) for q in children)
                boxes.append((c, None))
                break
    return boxes


def mesh_layout(mesh, key, overlay=None):
    """Share the actual knot spans and edited profile scales with sampling."""
    corner = CORNERS[key[1]]
    root = Cell(*(z for v in corner for z in (v * 0.5, v * 0.5 + 0.5)))
    lr_detail = None
    changes = []
    for detail in mesh._in_cell.get(key, ()):
        if detail.lr is not None:
            lr_detail = detail
            continue
        changes.extend(detail.changes(key, mesh._values))
    lr = lr_detail.lr if lr_detail else None
    splits = list(changes)
    # A nested handle may be dormant at only one endpoint of a drag.
    if overlay is not None:
        for detail in overlay._in_cell.get(key, ()):
            if detail.lr is None:
                splits.extend(detail.changes(key, overlay._values))
        splits.sort(key=lambda change: change[0].anchor)
    return root, _pieces(root, lr, splits), lr_detail, changes


def mesh_pieces(mesh, key, orders, overlay=None, *, support=None):
    """Start with the actual half-cell and knot spans. Keep chart derivatives."""
    root, boxes, lr_detail, changes = mesh_layout(mesh, key, overlay)
    if support is not None:
        boxes = [(c, i) for c, i in boxes if support.touches(key[0], c)]
        if not boxes:
            raise ValueError("edit support misses every root in a selected sector")
    base = mesh._net(key)
    cells = []
    nets = {ij: [] for ij in orders}
    lr = lr_detail.lr if lr_detail else None
    origin = lr_detail.blend(mesh._values) if lr_detail else None
    for cell, idx in boxes:
        cells.append(cell)
        for ij in orders:
            restrict_net = pole_subnet if ij == (0, 0) and key in mesh._singular else _subnet
            nets[ij].append(restrict_net(base[ij], root, cell))
        if idx is not None:
            corrections = lr.field_nets(idx, orders, mesh._values, origin, lr_detail.gain)
            for (i, j), correction in corrections:
                net = nets[i, j][-1]
                p, q = net.shape[:2]
                lift = restrict(correction, elevation(3 - i, p - 1), elevation(3 - j, q - 1))
                nets[i, j][-1] = net + lift
    return cells, {ij: np.stack(rows) for ij, rows in nets.items()}, changes


def _profile_bounds(distance, scale, order, sharp):
    """Tight univariate extrema from endpoints and stationary values."""
    low, high = np.clip(distance.lo, 0, 1), np.clip(distance.hi, 0, 1)
    left, right = (_profile(x, 1, order, sharp) for x in (low, high))
    result = []
    for i, (a, b) in enumerate(zip(left, right)):
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        if not sharp:
            # The smooth profile decreases throughout. Its first derivative
            # reaches -3 at 5/8 and its second reaches +/-16 at span ends.
            if i == 1:
                lo = np.where((low <= 0.625) & (high >= 0.625), -3.0, lo)
            if i == 2:
                lo = np.where((low <= 0.5) & (high >= 0.5), -16.0, lo)
                hi = np.where((low <= 0.75) & (high >= 0.75), 16.0, hi)
        result.append(Bounds(lo, hi) * scale**i)
    return result


def add_details(fields, boxes, anchor, frame, changes, corner, cosine, g2):
    """Enclose the telescoping sum of active homogeneous displacements."""
    u, v = Bounds(boxes[:, 0], boxes[:, 1]), Bounds(boxes[:, 2], boxes[:, 3])
    order = 2 if (2, 0) in fields else 1
    mapped = None
    for window, level, delta in changes:
        if cosine is not None and window.sharp_axis is None:
            if mapped is None:
                x, y, first, second = detail_coordinates(u, v, corner, cosine, order, g2=g2)
                mapped = dict.fromkeys(fields, 0.0)
            target = mapped
            s, t = window.distances(x, y)
        else:
            target = fields
            s, t = window.distances(u, v)
        r = 4.0**level
        su, sv = window.scales
        a = _profile_bounds(s * r, su * r, order, window.sharp_axis == 0)
        b = _profile_bounds(t * r, sv * r, order, window.sharp_axis == 1)
        local = np.broadcast_to(delta, (len(boxes), 4)).copy()
        local[:, :3] -= anchor * delta[3]
        local[:, :3] = np.einsum("ij,ijk->ik", local[:, :3], frame)
        for i, j in fields:
            target[i, j] += (a[i] * b[j])[:, None] * local
    if mapped is not None:
        add_transformed(fields, mapped, first, second)
