"""Evaluation of an extracted rational tensor-product cell in a local frame."""

from math import comb
from typing import NamedTuple

import numpy as np


class Derivatives(NamedTuple):
    point: np.ndarray
    du: np.ndarray
    dv: np.ndarray
    duu: np.ndarray
    duv: np.ndarray
    dvv: np.ndarray


def bernstein(x, degree):
    return np.column_stack(
        [comb(degree, i) * x**i * (1 - x) ** (degree - i) for i in range(degree + 1)]
    )


class BezierCell:
    def __init__(self, cell, degrees, matrix, homogeneous):
        self.cell = cell
        self.p, self.q = degrees
        self.h = cell.u1 - cell.u0, cell.v1 - cell.v0
        self.origin = homogeneous[0, :3] / homogeneous[0, 3]
        local = homogeneous.copy()
        local[:, :3] -= self.origin * local[:, 3:]
        self.net = (matrix.T @ local).reshape(self.p + 1, self.q + 1, 4)
        self.nets = {(0, 0): self.net}

    def derivative_net(self, i, j):
        if (i, j) not in self.nets:
            if i:
                self.nets[i, j] = np.diff(self.derivative_net(i - 1, j), axis=0) * (
                    (self.p - i + 1) / self.h[0]
                )
            else:
                self.nets[i, j] = np.diff(self.derivative_net(i, j - 1), axis=1) * (
                    (self.q - j + 1) / self.h[1]
                )
        return self.nets[i, j]

    def evaluate(self, u, v, order):
        s, t = (u - self.cell.u0) / self.h[0], (v - self.cell.v0) / self.h[1]
        bu = [bernstein(s, self.p - i) for i in range(min(order, self.p) + 1)]
        bv = [bernstein(t, self.q - j) for j in range(min(order, self.q) + 1)]

        def field(i, j):
            if i > self.p or j > self.q:
                return np.zeros((len(s), 4))
            return np.einsum("ni,nj,ijc->nc", bu[i], bv[j], self.derivative_net(i, j))

        h = field(0, 0)
        w = h[:, 3:]
        p = h[:, :3] / w
        point = p + self.origin
        if order == 0:
            return (point,)
        hu, hv = field(1, 0), field(0, 1)
        du, dv = (hu[:, :3] - p * hu[:, 3:]) / w, (hv[:, :3] - p * hv[:, 3:]) / w
        if order == 1:
            return point, du, dv
        huu, huv, hvv = field(2, 0), field(1, 1), field(0, 2)
        duu = (huu[:, :3] - p * huu[:, 3:] - 2 * du * hu[:, 3:]) / w
        duv = (huv[:, :3] - p * huv[:, 3:] - du * hv[:, 3:] - dv * hu[:, 3:]) / w
        dvv = (hvv[:, :3] - p * hvv[:, 3:] - 2 * dv * hv[:, 3:]) / w
        return point, du, dv, duu, duv, dvv

    def hull(self):
        return self.origin + self.net[..., :3] / self.net[..., 3:]
