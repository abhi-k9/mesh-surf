"""Evaluation of an extracted rational tensor-product cell in a local frame."""

from math import comb
from typing import NamedTuple

import numpy as np

from ._lr import extraction


class SurfaceFrame(NamedTuple):
    """Position, native first partials and an oriented unit normal.

    The last dimension is XYZ. The two tangents keep their parameter
    speed and angle. At an irregular cubic corner they can both be zero
    while the surface has a limiting normal.
    """

    point: np.ndarray
    du: np.ndarray
    dv: np.ndarray
    normal: np.ndarray


class TangentFrame(NamedTuple):
    """Chart tangents with oriented leading vectors at cubic singularities.

    At a pole the vectors are the pure second partials signed to follow
    increasing chart coordinates. They are not native first derivatives.
    """

    point: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    normal: np.ndarray
    at_pole: np.ndarray


class Derivatives(NamedTuple):
    point: np.ndarray
    du: np.ndarray
    dv: np.ndarray
    duu: np.ndarray
    duv: np.ndarray
    dvv: np.ndarray


def bernstein(x, degree):
    if degree in (4, 5):
        y = 1 - x
        x2, y2 = x * x, y * y
        x4, y4 = x2 * x2, y2 * y2
        if degree == 4:
            return np.column_stack((y4, 4 * x * y2 * y, 6 * x2 * y2, 4 * x2 * x * y, x4))
        mid = 10 * x2 * y2
        return np.column_stack((y4 * y, 5 * x * y4, mid * y, mid * x, 5 * x4 * y, x4 * x))
    if degree == 3:
        y = 1 - x
        x2, y2 = x * x, y * y
        return np.column_stack((y2 * y, 3 * x * y2, 3 * x2 * y, x2 * x))
    if degree == 2:
        y = 1 - x
        return np.column_stack((y * y, 2 * x * y, x * x))
    if degree == 1:
        return np.column_stack((1 - x, x))
    return np.column_stack(
        [comb(degree, i) * x**i * (1 - x) ** (degree - i) for i in range(degree + 1)]
    )


def tensor_field(bu, bv, net):
    """Evaluate one fixed tensor net at paired samples with a matrix product."""
    if bu.shape[1] >= 7 and len(bu) >= 32:
        # Contract in u first for high-degree corner sectors. The largest
        # per-sample temporary then has 4*(q+1) entries instead of (p+1)*(q+1).
        channels = net.reshape(bu.shape[1], bv.shape[1], 4).swapaxes(1, 2)
        strip = bu @ channels.reshape(bu.shape[1], -1)
        return np.einsum("ijk,ik->ij", strip.reshape(len(bu), 4, -1), bv)
    weights = (bu[:, :, None] * bv[:, None, :]).reshape(len(bu), -1)
    return weights @ net.reshape(-1, 4)


def indexed_field(bu, bv, nets, indices, runs=None):
    """Evaluate a batch of equal-degree fields in the original sample order."""
    if len(nets) == 1:
        return tensor_field(bu, bv, nets[0])
    n = len(bu)
    weights = (bu[:, :, None] * bv[:, None, :]).reshape(n, 1, -1)
    if runs is not None:
        out = np.empty((n, 4))
        for part, net in zip(runs, nets, strict=True):
            out[part] = weights[part, 0] @ net.reshape(-1, 4)
        return out
    return (weights @ np.asarray(nets)[indices].reshape(n, -1, 4))[:, 0]


class BezierCell:
    def __init__(self, layout, index, degrees, homogeneous):
        self.cell = layout.mesh.cells[index]
        self.p, self.q = degrees
        self.h = self.cell.u1 - self.cell.u0, self.cell.v1 - self.cell.v0
        self.origin = homogeneous[0, :3] / homogeneous[0, 3]
        local = homogeneous.copy()
        local[:, :3] -= self.origin * local[:, 3:]
        self.net = (layout.matrix(index).T @ local).reshape(self.p + 1, self.q + 1, 4)
        self.nets = {(0, 0): self.net}
        keys = layout.support[index]
        # A short interval inside a wide basis loses precision when adjacent
        # extracted ordinates are subtracted twice. Use the original basis there.
        self.narrow = any(
            k[d][-1] - k[d][0] > 2 * (degrees[d] + 1) * self.h[d] for k in keys for d in (0, 1)
        )
        if self.narrow:
            self.local = local
            self.keys = keys
            self.factors = {k: layout.factors[k] for k in keys}

    def derivative_net(self, i, j):
        if (i, j) not in self.nets:
            if self.narrow:
                matrix = extraction(self.keys, self.factors, self.cell, i, j)
                self.nets[i, j] = (matrix.T @ self.local).reshape(self.p + 1 - i, self.q + 1 - j, 4)
            elif i:
                self.nets[i, j] = np.diff(self.derivative_net(i - 1, j), axis=0) * (
                    (self.p - i + 1) / self.h[0]
                )
            else:
                self.nets[i, j] = np.diff(self.derivative_net(i, j - 1), axis=1) * (
                    (self.q - j + 1) / self.h[1]
                )
        return self.nets[i, j]

    def hull(self):
        return self.origin + self.net[..., :3] / self.net[..., 3:]


def evaluate(cells, indices, u, v, order):
    """Evaluate one batch, gathering the requested cells in sample order."""
    first = cells[0]
    if len(cells) == 1:
        s = (u - first.cell.u0) / first.h[0]
        t = (v - first.cell.v0) / first.h[1]
        origin = first.origin
    else:
        a, b, c, d = np.asarray([x.cell for x in cells])[indices].T
        s, t = (u - a) / (b - a), (v - c) / (d - c)
        origin = np.asarray([x.origin for x in cells])[indices]

    bu = [bernstein(s, first.p - i) for i in range(min(order, first.p) + 1)]
    bv = [bernstein(t, first.q - j) for j in range(min(order, first.q) + 1)]

    def field(i, j):
        if i > first.p or j > first.q:
            return np.zeros((len(s), 4))
        nets = [cell.derivative_net(i, j) for cell in cells]
        return indexed_field(bu[i], bv[j], nets, indices)

    return rational_jet(field, order, origin)


def rational_jet(field, order, origin=0.0):
    """Project arbitrary channels using the final homogeneous weight."""
    h = field(0, 0)
    w = h[:, -1:]
    p = h[:, :-1] / w
    point = p + origin
    if order == 0:
        return (point,)
    hu, hv = field(1, 0), field(0, 1)
    du, dv = (hu[:, :-1] - p * hu[:, -1:]) / w, (hv[:, :-1] - p * hv[:, -1:]) / w
    if order == 1:
        return point, du, dv
    huu, huv, hvv = field(2, 0), field(1, 1), field(0, 2)
    duu = (huu[:, :-1] - p * huu[:, -1:] - 2 * du * hu[:, -1:]) / w
    duv = (huv[:, :-1] - p * huv[:, -1:] - du * hv[:, -1:] - dv * hu[:, -1:]) / w
    dvv = (hvv[:, :-1] - p * hvv[:, -1:] - 2 * dv * hv[:, -1:]) / w
    return point, du, dv, duu, duv, dvv
