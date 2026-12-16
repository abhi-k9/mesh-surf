"""Batched derivative intervals shared by face and trace interpolation checks."""

from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ._bezier import rational_jet
from ._bounds import Bounds
from ._mesh_bounds import _restriction, add_details
from ._spatial import _groups as cell_groups

_GROUP_SIZE = 128
_PAD = 512 * np.finfo(float).eps


class _Context(NamedTuple):
    """Scale per rectangle and optional shared compact edits."""

    scales: np.ndarray
    details: tuple | None = None
    weight_floor: float | None = None


def _panel_group(group):
    # Each panel cell has its own origin. Derivatives are translation
    # invariant and _fields centers each row independently. The numerical
    # allowance must still account for the original position of that cell.
    roots = np.concatenate([boxes for boxes, _, _ in group])
    scales = np.concatenate([source.scales for _, _, source in group])
    nets = {k: np.concatenate([fields[k] for _, fields, _ in group]) for k in group[0][1]}
    return roots, nets, _Context(scales)


def native_cells(
    surface, charts, frame, *, second_order=True, panel_ids=None, overlay=None, support=None
):
    """Collect derivative nets in native units. Panel charts use the key -1."""
    sectors = support.sectors if support is not None else None
    cells = defaultdict(list)
    for source, boxes, fields in cell_groups(
        surface,
        charts,
        second_order,
        frame,
        panel_ids=panel_ids,
        overlay=overlay,
        sectors=sectors,
        support=support,
    ):
        chart = -1 if source.chart is None else source.chart
        # A group shares its degree, local frame, compact edits and weight floor.
        context = _Context(
            np.full(len(boxes), source.scale.max()), source.details, source.weight_floor
        )
        cells[chart].append((np.asarray(boxes), fields, context))
    if sectors is not None:
        # Keep quadrant indices stable for direct lookup. Empty groups
        # have no intersections and require no geometry extraction.
        for f, groups in cells.items():
            active = iter(groups)
            cells[f] = [
                next(active) if (f, k) in sectors else (np.empty((0, 4)), {}, _Context(np.empty(0)))
                for k in range(4)
            ]
    if -1 in cells and len(cells[-1]) > 1:
        panel = cells[-1]
        cells[-1] = [
            _panel_group(panel[i : i + _GROUP_SIZE]) for i in range(0, len(panel), _GROUP_SIZE)
        ]
    return cells


def _transforms(sizes, spans):
    """Restrict all requested Bernstein degrees on one axis in a single pass.

    Row k at degree d is the coefficient vector of
    (1-a+a*z)**(d-k) * (1-b+b*z)**k. Appending a factor at a gives
    rows 0 through d-1. Append one at b to the last row to get row d.
    """
    n = len(spans)
    if n <= 8:
        # Small groups on split cells often repeat the same dyadic strips.
        return {m: np.stack([_matrix(m, a, b) for a, b in spans]) for m in sizes}
    a, b = spans.T
    prev = np.ones((n, 1, 1))
    result = {1: prev} if 1 in sizes else {}
    for d in range(1, max(sizes)):
        matrix = np.zeros((n, d + 1, d + 1))
        matrix[:, :d, :d] = (1 - a[:, None, None]) * prev
        matrix[:, :d, 1:] += a[:, None, None] * prev
        matrix[:, d, :d] = (1 - b[:, None]) * prev[:, -1]
        matrix[:, d, 1:] += b[:, None] * prev[:, -1]
        if d + 1 in sizes:
            result[d + 1] = matrix
        prev = matrix
    return result


@lru_cache(maxsize=1024)
def _matrix(size, a, b):
    return _restriction(size - 1, a, b)


def _fields(roots, nets, source, boxes, ids, frame=None, *, weighted=False):
    """Enclose the requested fields in a fixed frame per clipped UV box."""
    n = len(boxes)
    root = roots.reshape(n, 2, 2)
    fractions = (boxes.reshape(n, 2, 2) - root[:, :, :1]) / (root[:, :, 1:] - root[:, :, :1])
    # A positive interval can round to zero at the endpoint in normalized UV.
    low = np.maximum(0, fractions[:, :, 0] - _PAD)
    high = np.minimum(1, fractions[:, :, 1] + _PAD)
    spans = np.stack((low, high), axis=2)
    rows = _transforms({net.shape[1] for net in nets.values()}, spans[:, 0])
    columns = _transforms({net.shape[2] for net in nets.values()}, spans[:, 1])
    fields = {}

    def restrict(net):
        m, k = net.shape[1:3]
        # Restrict the derivative nets directly in the original UV units.
        selected = net if len(net) == 1 else net[ids]
        strip = (rows[m] @ selected.reshape(len(selected), m, -1)).reshape(n, m, k, 4)
        return columns[k][:, None] @ strip

    position = restrict(nets[0, 0])
    w = position[:, 0, 0, 3:]
    anchor = position[:, 0, 0, :3] / np.where(w > 0, w, 1)
    for key, net in nets.items():
        values = position if key == (0, 0) else restrict(net)
        values[..., :3] -= anchor[:, None, None] * values[..., 3:]
        if frame is not None:
            values[..., :3] = values[..., :3] @ frame[:, None]
        fields[key] = Bounds(values.min(axis=(1, 2)), values.max(axis=(1, 2)))
    if source.details:
        if frame is None:
            frame = np.broadcast_to(np.eye(3), (n, 3, 3))
        add_details(fields, boxes, anchor, frame, *source.details)
        # Positive rational control weights bound the denominator even when
        # independent detail intervals lose the correlation between terms.
        weights = fields[0, 0].lo[:, 3]
        weights[weights <= 0] = source.weight_floor
    if weighted:
        # The geometry and its displacement share W throughout a drag.
        # W times each tangent retains the common factor in both fields.
        h = fields[0, 0]
        point = h[:, :3] / h[:, 3:]
        if not source.details and np.all(position[..., 3] > 0):
            ratios = position[..., :3] / position[..., 3:]
            point = Bounds(ratios.min(axis=(1, 2)), ratios.max(axis=(1, 2)))

        def tangent(f):
            return f[:, :3] - point * f[:, 3:]

        return point, tangent(fields[1, 0]), tangent(fields[0, 1])
    return rational_jet(lambda i, j: fields[i, j], 2 if (2, 0) in nets else 1)


def _hits(cells, low, high):
    """List every clipped rectangle, including both sides of a constant knot."""
    constant = low == high
    for start in range(0, len(cells), _GROUP_SIZE):
        block = cells[start : start + _GROUP_SIZE]
        left = block[:, None, (0, 2)]
        right = block[:, None, (1, 3)]
        hit = ((low < right) & (high > left)) | (constant & (low >= left) & (low <= right))
        ids, rows = np.nonzero(hit.all(axis=2))
        for offset in range(0, len(ids), 1024):
            part = slice(offset, offset + 1024)
            yield ids[part] + start, rows[part]


def overlaps(cells, low, high, *, first_only=False, frames=None, weighted=False):
    """Enclose all cell intersections of a batch of query rectangles.

    Rows can repeat within a batch. Accumulate every incident cell's
    first derivatives. A Hessian needs a cell containing the whole query.
    With weighted=True, return position and W times the two first partials.
    """
    for roots, nets, source in cells:
        if (first_only or weighted) and (2, 0) in nets:
            # Reuse a positional snapshot without restricting its Hessian.
            nets = {key: net for key, net in nets.items() if sum(key) <= 1}
        for ids, rows in _hits(roots, low, high):
            boxes = roots[ids]
            left, right = boxes[:, (0, 2)], boxes[:, (1, 3)]
            lo = np.maximum(low[rows], left)
            hi = np.minimum(high[rows], right)
            clipped = np.column_stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]))
            inside = ((lo == low[rows]) & (hi == high[rows])).all(axis=1)
            # Extreme native units can push second partials or span factors
            # outside the normal range. Only use first derivatives there.
            normal = np.finfo(float)
            span = right - left
            inside &= ((span < np.sqrt(normal.max)) & (span > np.sqrt(normal.tiny))).all(axis=1)
            yield (
                rows,
                source.scales[ids],
                inside,
                _fields(
                    boxes,
                    nets,
                    source,
                    clipped,
                    ids,
                    None if frames is None else frames[rows],
                    weighted=weighted,
                ),
            )
