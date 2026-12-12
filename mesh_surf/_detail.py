"""Compact smooth and one-sided basis additions, evaluated without a refinement tree."""

from dataclasses import dataclass

import numpy as np

from ._bezier import bernstein, tensor_field
from ._fan import CORNERS, HALVES, QUARTERS, restrict
from ._lr import RefinementError

# Integral of a quadratic cardinal B-spline after an initial constant interval.
_PROFILE = np.array(
    [[1, 1, 1, 1], [1, 1, 1, 5 / 6], [5 / 6, 2 / 3, 1 / 3, 1 / 6], [1 / 6, 0, 0, 0]]
)
_ORDERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))


def _profile(distance, scale, order, sharp):
    """Values and derivatives in the original chart, including reflection sign."""
    if sharp:
        s = 1 - distance
        return (s**3, -3 * s**2 * scale, 6 * s * scale**2)[: order + 1]
    scaled = 4 * distance
    spans = np.minimum(scaled.astype(int), 3)
    local = scaled - spans
    net = _PROFILE[spans]
    values = []
    for j in range(order + 1):
        value = np.einsum("ij,ij->i", bernstein(local, 3 - j), net) * scale**j
        if j == 0:
            value = np.where(spans == 0, 1.0, np.clip(value, 0.0, 1.0))
        values.append(value)
        if j < order:
            net = np.diff(net, axis=1) * (4 * (3 - j))
    return values


@dataclass(frozen=True)
class Window:
    """A compact function's coordinates on one participating half-cell."""

    anchor: tuple
    scales: tuple
    sharp_axis: int | None = None

    def distances(self, u, v):
        return (u - self.anchor[0]) * self.scales[0], (v - self.anchor[1]) * self.scales[1]


def _edge_limits(matrix, window, corner):
    """Coefficient-wise lower bounds relative to the crease profile.

    Inward (1-t)^3 has just one nonzero Bernstein ordinate. Along that
    row, compare each cubic span with the actual taper toward the endpoint.
    """
    normal = window.sharp_axis
    tangent = 1 - normal
    trace = np.take(matrix, 0 if window.scales[normal] > 0 else -1, axis=normal)
    if window.scales[tangent] < 0:
        trace = trace[::-1]
    pieces = QUARTERS if abs(window.scales[tangent]) == 2 else HALVES
    a = CORNERS[corner][tangent] * 0.5
    start = a if window.scales[tangent] > 0 else a + 0.5
    offset = round(4 * (start - window.anchor[tangent]) * window.scales[tangent])
    profile = _PROFILE[offset : offset + len(pieces)]
    active = profile > 0
    parts = np.array([m @ trace for m in pieces])
    return (parts[active] / profile[active, None]).min(axis=0)


class Detail:
    def __init__(self, cells, windows, base_id):
        # Smooth windows occupy disjoint quarters. At most two edge windows
        # can overlap a smooth one. Reserve at least 10% of each base coefficient.
        amounts = None
        for key, window in windows.items():
            ids, matrix = cells[key]
            if window.sharp_axis is None:
                x, y = (int(a < 0) for a in window.scales)
                net = restrict(matrix, HALVES[x], HALVES[y])
                minimum = net.min(axis=(0, 1))
                fraction = 0.5
            else:
                minimum = _edge_limits(matrix, window, key[1])
                fraction = 0.2
            lower = dict(zip(ids, minimum))
            if amounts is None:
                amounts = lower
            else:
                amounts = {k: min(a, lower.get(k, 0.0)) for k, a in amounts.items() if a > 0}
        self.gain = fraction * sum(amounts.values())
        if self.gain <= 0:
            raise RefinementError("no positive shared basis on the requested support")
        self.donors = {k: fraction * a / self.gain for k, a in amounts.items() if a > 0}
        self.windows = windows
        self.handles = [base_id]
        self.lr = None

    def blend(self, values):
        return sum(a * values[k] for k, a in self.donors.items())

    def select(self, window, u, v):
        """Find the innermost changing profile. Earlier profiles telescope."""
        s, t = window.distances(u, v)
        radius = np.maximum(s, t)
        mask = radius < 1
        rows = np.flatnonzero(mask)
        if len(self.handles) == 1:
            levels = np.zeros(len(rows), dtype=int)
        else:
            # For 4^(-k-1) <= r < 4^(-k), the active pair is k-1, k.
            r = radius[rows]
            exponent = np.frexp(r)[1]
            levels = np.where(r == 0, len(self.handles) - 1, (-exponent) // 2)
            levels = np.minimum(levels, len(self.handles) - 1)
        return rows, levels, s[rows], t[rows]

    def add_fields(self, fields, window, u, v, values, order, side):
        if self.lr is not None:
            self.lr.add_fields(fields, u, v, values, order, side, self)
            return
        rows, levels, s, t = self.select(window, u, v)
        if not len(rows):
            return
        reference = self.blend(values)
        scale = np.exp2(2.0 * levels)
        su, sv = window.scales
        bu = _profile(s * scale, su * scale, order, window.sharp_axis == 0)
        bv = _profile(t * scale, sv * scale, order, window.sharp_axis == 1)
        # Gather only pairs actually queried, even for deeply nested edits.
        active, inv = np.unique(levels, return_inverse=True)
        current = np.array([values[self.handles[i]] for i in active])[inv]
        previous = np.array([values[self.handles[i - 1]] if i else reference for i in active])[inv]
        fields[0, 0][rows] += self.gain * (previous - reference)
        delta = self.gain * (current - previous)
        for (i, j), field in fields.items():
            field[rows] += (bu[i] * bv[j])[:, None] * delta

    def add_basis(self, weights, window, u, v, side):
        if self.lr is not None:
            self.lr.add_basis(weights, np.array([u]), np.array([v]), side, self)
            return
        rows, levels, s, t = self.select(window, np.array([u]), np.array([v]))
        if not len(rows):
            return
        level = levels[0]
        scale = 4.0**level
        p = _profile(s * scale, 1, 0, window.sharp_axis == 0)[0][0]
        q = _profile(t * scale, 1, 0, window.sharp_axis == 1)[0][0]
        weight = self.gain * p * q
        weights[self.handles[level]] = weight
        if level:
            weights[self.handles[level - 1]] = self.gain - weight
        for k, a in self.donors.items():
            weights[k] -= a * (self.gain if level else weight)


def fields_for(net, s, t, order):
    """Base homogeneous fields on one half-cell of a unit quad."""
    bu = [bernstein(s, 3 - i) for i in range(order + 1)]
    bv = [bernstein(t, 3 - j) for j in range(order + 1)]
    return {(i, j): tensor_field(bu[i], bv[j], net[i, j]) for i, j in _ORDERS if i + j <= order}
