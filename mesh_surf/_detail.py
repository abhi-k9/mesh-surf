"""Compact smooth and one-sided basis additions, evaluated without a refinement tree."""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from ._bezier import bernstein, tensor_field
from ._corner import elevation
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


@lru_cache(maxsize=256)
def _left(degree, end):
    return np.array(
        [
            [
                comb(i, j) * end**j * (1 - end) ** (i - j) if i >= j else 0.0
                for j in range(degree + 1)
            ]
            for i in range(degree + 1)
        ]
    )


def _smooth_limits(matrix, window):
    x, y = (int(a < 0) for a in window.scales)
    if len(matrix) == 4:
        net = restrict(matrix, HALVES[x], HALVES[y])
    else:
        # The shear moves each half-cell coordinate by at most 27/512.
        left = _left(len(matrix) - 1, 9 / 16)
        pieces = left, left[::-1, ::-1]
        net = restrict(matrix, pieces[x], pieces[y])
    return net.min(axis=(0, 1))


def _edge_limits(matrix, window, corner):
    """Coefficient-wise lower bounds relative to the crease profile.

    Compare each span with the actual taper toward the endpoint, elevating
    the profile to the same degree as the cell before computing ratios.
    """
    normal = window.sharp_axis
    tangent = 1 - normal
    net = matrix.swapaxes(0, normal)
    if window.scales[normal] < 0:
        net = net[::-1]
    if window.scales[tangent] < 0:
        net = net[:, ::-1]
    degree = len(net) - 1
    lift = elevation(3, degree)
    inward = lift[:, 0]
    count = np.count_nonzero(inward)
    halves = HALVES
    if degree != 3:
        half = _left(degree, 0.5)
        halves = half, half[::-1, ::-1]
    pieces = halves
    if abs(window.scales[tangent]) == 2:
        pieces = QUARTERS if degree == 3 else tuple(i @ j for j in halves for i in halves)
    a = CORNERS[corner][tangent] * 0.5
    start = a if window.scales[tangent] > 0 else a + 0.5
    offset = round(4 * (start - window.anchor[tangent]) * window.scales[tangent])
    profile = _PROFILE[offset : offset + len(pieces)] @ lift.T
    mask = profile > 0
    parts = np.array([m @ net[:count] for m in pieces])
    parts = (parts / inward[None, :count, None, None]).min(axis=1)
    return (parts[mask] / profile[mask, None]).min(axis=0)


class Detail:
    def __init__(self, cells, windows, base_id):
        # Smooth windows occupy disjoint quarters. At most two edge windows
        # can overlap a smooth one. Reserve at least 10% of each base coefficient.
        amounts = None
        for key, window in windows.items():
            ids, matrix = cells[key]
            if window.sharp_axis is None:
                minimum = _smooth_limits(matrix, window)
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

    def changes(self, key, values):
        """Nonzero homogeneous displacements of the nested profiles in a cell."""
        previous = self.blend(values)
        for level, handle in enumerate(self.handles):
            current = values[handle]
            delta = self.gain * (current - previous)
            if np.any(delta):
                yield self.windows[key], level, delta
            previous = current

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


def _basis_orders(x, degree, order):
    """Reuse powers across the three Bernstein degrees of a high-order jet."""
    if degree <= 5:
        return [bernstein(x, degree - i) for i in range(order + 1)]
    y = 1 - x
    xp, yp = [1.0, x], [1.0, y]
    for _ in range(2, degree + 1):
        xp.append(xp[-1] * x)
        yp.append(yp[-1] * y)
    return [
        np.column_stack([comb(p, i) * xp[i] * yp[p - i] for i in range(p + 1)])
        for p in range(degree, degree - order - 1, -1)
    ]


def fields_for(net, s, t, order):
    """Base homogeneous fields on one half-cell of a unit quad."""
    degree = len(net[0, 0]) - 1
    bu, bv = _basis_orders(s, degree, order), _basis_orders(t, degree, order)
    return {(i, j): tensor_field(bu[i], bv[j], net[i, j]) for i, j in _ORDERS if i + j <= order}
