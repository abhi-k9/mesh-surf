"""Batched derivative intervals shared by face and trace interpolation checks."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from ._bezier import rational_jet
from ._bounds import Bounds
from ._mesh_bounds import _restriction, add_details
from ._spatial import _groups as cell_groups

_PAD = 512 * np.finfo(float).eps


def native_cells(surface, charts, frame):
    """Collect derivative nets in native units. Panel charts use the key -1."""
    cells = defaultdict(list)
    for source, boxes, fields in cell_groups(surface, charts, True, frame):
        chart = -1 if source.chart is None else source.chart
        for i, cell in enumerate(boxes):
            nets = {k: values[i] for k, values in fields.items()}
            cells[chart].append((cell, nets, source))
    return cells


def _transforms(size, spans):
    """Reuse the same one-dimensional restrictions on dyadic strips."""
    return np.stack([_matrix(size, a, b) for a, b in spans])


@lru_cache(maxsize=1024)
def _matrix(size, a, b):
    return _restriction(size - 1, a, b)


def _fields(cell, nets, source, boxes):
    """Enclose all six homogeneous fields on each clipped UV box."""
    n = len(boxes)
    root = np.asarray(cell).reshape(2, 2)
    fractions = (boxes.reshape(n, 2, 2) - root[:, :1]) / (root[:, 1:] - root[:, :1])
    # A positive interval can round to zero at the endpoint in normalized UV.
    low = np.maximum(0, fractions[:, :, 0] - _PAD)
    high = np.minimum(1, fractions[:, :, 1] + _PAD)
    spans = np.stack((low, high), axis=2)
    rows, columns = {}, {}
    fields = {}

    def restrict(net):
        m, k = net.shape[:2]
        if m not in rows:
            rows[m] = _transforms(m, spans[:, 0])
        if k not in columns:
            columns[k] = _transforms(k, spans[:, 1])
        # Restrict the derivative nets directly in the original UV units.
        strip = (rows[m] @ net.reshape(m, -1)).reshape(n, m, k, 4)
        return columns[k][:, None] @ strip

    position = restrict(nets[0, 0])
    w = position[:, 0, 0, 3:]
    anchor = position[:, 0, 0, :3] / np.where(w > 0, w, 1)
    for key, net in nets.items():
        values = position if key == (0, 0) else restrict(net)
        values[..., :3] -= anchor[:, None, None] * values[..., 3:]
        fields[key] = Bounds(values.min(axis=(1, 2)), values.max(axis=(1, 2)))
    if source.details:
        frame = np.broadcast_to(np.eye(3), (n, 3, 3))
        add_details(fields, boxes, anchor, frame, *source.details)
        # Positive rational control weights bound the denominator even when
        # independent detail intervals lose the correlation between terms.
        weights = fields[0, 0].lo[:, 3]
        weights[weights <= 0] = source.weight_floor
    return rational_jet(lambda i, j: fields[i, j], 2)


def overlaps(cells, low, high):
    """Yield derivative intervals for every intersected native cell.

    A line parallel to a knot can have zero width on one axis. Include
    both incident cells there, even for a trace along the chart perimeter.
    Only use second derivatives when a full box fits in one smooth cell.
    """
    constant = low == high
    for cell, nets, source in cells:
        a, b, c, d = cell
        hit = ((low < (b, d)) & (high > (a, c))) | (constant & (low >= (a, c)) & (low <= (b, d)))
        rows = np.flatnonzero(hit.all(axis=1))
        if not len(rows):
            continue
        lo = np.maximum(low[rows], (a, c))
        hi = np.minimum(high[rows], (b, d))
        boxes = np.column_stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]))
        inside = ((lo == low[rows]) & (hi == high[rows])).all(axis=1)
        # Extreme native units can push second partials or span factors
        # outside the normal range. Only use the first-order bound there.
        normal = np.finfo(float)
        cell_span = np.array([b - a, d - c])
        if (cell_span >= np.sqrt(normal.max)).any() or (cell_span <= np.sqrt(normal.tiny)).any():
            inside[:] = False
        yield rows, source.scale.max(), inside, _fields(cell, nets, source, boxes)
