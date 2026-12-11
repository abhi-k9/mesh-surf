"""Flat LR knot meshes, local tensor-product basis splitting and Bézier extraction."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from itertools import pairwise, product
from typing import NamedTuple

import numpy as np


class Cell(NamedTuple):
    """Closed parameter bounds of one polynomial cell."""

    u0: float
    u1: float
    v0: float
    v1: float

    def span(self, axis):
        return self[2 * axis : 2 * axis + 2]


class Line(NamedTuple):
    axis: int
    value: float
    start: float
    end: float
    multiplicity: int


def minimum_order(pieces, lo, hi):
    order = float("inf")
    for start, end, m in pieces:
        if end <= lo:
            continue
        if start > lo:
            return 0
        order = min(order, m)
        if end >= hi:
            return order
        lo = end
    return 0


def spans(knots):
    return list(pairwise(dict.fromkeys(knots)))


def tensor_basis(ku, kv, degrees):
    pu, pv = degrees
    return {
        (ku[i : i + pu + 2], kv[j : j + pv + 2]): 1.0
        for i in range(len(ku) - pu - 1)
        for j in range(len(kv) - pv - 1)
    }


class KnotMesh:
    def __init__(self, domain, lines, cells):
        self.domain = domain
        self.lines = lines  # (direction, value) -> disjoint (start, end, multiplicity) intervals
        self.cells = tuple(sorted(cells))
        self.coordinates = [sorted(x for d, x in lines if d == axis) for axis in range(2)]

    @classmethod
    def tensor(cls, ku, kv):
        domain = Cell(ku[0], ku[-1], kv[0], kv[-1])
        lines = {
            (d, x): ((*domain.span(1 - d), knots.count(x)),)
            for d, knots in enumerate((ku, kv))
            for x in set(knots)
        }
        cells = (Cell(*u, *v) for u, v in product(spans(ku), spans(kv)))
        return cls(domain, lines, cells)

    def edit(self, line):
        d, x, lo, hi, target = line
        for y in (lo, hi):
            if not any(a <= x <= b for a, b, _ in self.lines.get((1 - d, y), ())):
                raise ValueError("each segment end must meet a transverse mesh line")
        old = self.lines.get((d, x), ())
        cuts = sorted({lo, hi, *(v for a, b, _ in old for v in (a, b))})
        new = []
        raising_smoothness = False
        for a, b in pairwise(cuts):
            old_m = minimum_order(old, a, b)
            m = target if lo <= a and b <= hi else old_m
            raising_smoothness |= m < old_m
            if m:
                if new and new[-1][1:] == (a, m):
                    new[-1] = new[-1][0], b, m
                else:
                    new.append((a, b, m))
        if tuple(new) == old:
            return self, False
        cells = []
        for cell in self.cells:
            left, right = cell.span(d)
            bottom, top = cell.span(1 - d)
            if left < x < right and lo < top and bottom < hi:
                if bottom < lo or hi < top:
                    raise ValueError("segment terminates inside a cell")
                for part in ((left, x), (x, right)):
                    cells.append(Cell(*part, bottom, top) if d == 0 else Cell(bottom, top, *part))
            else:
                cells.append(cell)
        return KnotMesh(self.domain, self.lines | {(d, x): tuple(new)}, cells), raising_smoothness

    def splitter(self, key):
        for d, knots in enumerate(key):
            other = key[1 - d]
            coords = self.coordinates[d]
            for i in range(bisect_right(coords, knots[0]), bisect_left(coords, knots[-1])):
                x = coords[i]
                if minimum_order(self.lines[d, x], other[0], other[-1]) > knots.count(x):
                    return d, x
        return None

    def split(self, entries):
        """Split scaled coefficients, merging identical children. Works on scalars or vectors."""
        done = {}
        while entries:
            children = {}
            for key, payload in entries.items():
                split = self.splitter(key)
                if split is None:
                    done[key] = done.get(key, 0.0) + payload
                    continue
                d, x = split
                k = key[d]
                augmented = tuple(sorted((*k, x)))
                a = 1.0 if x >= k[-2] else (x - k[0]) / (k[-2] - k[0])
                b = 1.0 if x <= k[1] else (k[-1] - x) / (k[-1] - k[1])
                for child, factor in ((augmented[:-1], a), (augmented[1:], b)):
                    ck = (child, key[1]) if d == 0 else (key[0], child)
                    children[ck] = children.get(ck, 0.0) + factor * payload
            entries = children
        return done

    def basis(self, degrees):
        # Start from the coarsest full lines of the current mesh. No edit history is needed.
        full = []
        for d in range(2):
            lo, hi = self.domain.span(1 - d)
            full.append(
                tuple(
                    x
                    for x in self.coordinates[d]
                    for _ in range(minimum_order(self.lines[d, x], lo, hi))
                )
            )
        return self.split(tensor_basis(*full, degrees))


class CellIndex:
    """Balanced bounding-box index, independent of refinement history."""

    def __init__(self, cells):
        self.bounds = np.asarray(cells, dtype=float)
        self.root = self._build(np.arange(len(cells)))

    def _build(self, ids):
        boxes = self.bounds[ids]
        box = (boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max())
        if len(ids) <= 8:
            return box, ids, ()
        centers = boxes[:, ::2] + 0.5 * (boxes[:, 1::2] - boxes[:, ::2])
        axis = np.argmax(np.ptp(centers, axis=0))
        halves = np.array_split(ids[np.argsort(centers[:, axis], kind="stable")], 2)
        return box, None, tuple(self._build(half) for half in halves)

    def overlapping(self, region):
        u, U, v, V = region
        stack = [self.root]
        while stack:
            (a, b, c, d), ids, children = stack.pop()
            if U <= a or b <= u or V <= c or d <= v:
                continue
            if children:
                stack.extend(children)
            else:
                A, B, C, D = self.bounds[ids].T
                yield from ids[(u < B) & (A < U) & (v < D) & (C < V)]

    def scalar(self, u, v, side, domain):
        plus_u = u == domain.u0 or (u != domain.u1 and side[0] == "+")
        plus_v = v == domain.v0 or (v != domain.v1 and side[1] == "+")

        def contains(bounds):
            a, b, c, d = bounds
            return (a <= u < b if plus_u else a < u <= b) and (c <= v < d if plus_v else c < v <= d)

        stack = [self.root]
        while stack:
            box, ids, children = stack.pop()
            if contains(box):
                if children:
                    stack.extend(children)
                else:
                    for i in ids:
                        if contains(self.bounds[i]):
                            return i
        raise ValueError("parameter lies outside the panel domain")

    def locate(self, u, v, side, domain):
        result = np.full(len(u), -1, dtype=int)
        pos_u = np.where(u == domain.u0, True, (u != domain.u1) & (side[0] == "+"))
        pos_v = np.where(v == domain.v0, True, (v != domain.v1) & (side[1] == "+"))

        def inside(box, ix):
            a, b, c, d = box
            x, y = u[ix], v[ix]
            return (
                ((x > a) | ((x == a) & pos_u[ix]))
                & ((x < b) | ((x == b) & ~pos_u[ix]))
                & ((y > c) | ((y == c) & pos_v[ix]))
                & ((y < d) | ((y == d) & ~pos_v[ix]))
            )

        stack = [(self.root, np.arange(len(u)))]
        while stack:
            (box, ids, children), ix = stack.pop()
            ix = ix[inside(box, ix)]
            if not len(ix):
                continue
            if children:
                stack.extend((child, ix) for child in children)
            else:
                for i in ids:
                    result[ix[inside(self.bounds[i], ix)]] = i
        if np.any(result < 0):
            raise ValueError("parameter lies outside the panel domain")
        return result


@lru_cache(maxsize=8192)
def extract_1d(knots, a, b):
    """Bernstein coefficients on [a,b] by the Cox-de Boor recurrence."""
    level = [np.array([float(left <= a and b <= right)]) for left, right in pairwise(knots)]
    for degree in range(1, len(knots) - 1):
        result = []
        j = np.arange(degree)
        for i in range(len(level) - 1):
            coeff = np.zeros(degree + 1)
            first = knots[i + degree] - knots[i]
            last = knots[i + degree + 1] - knots[i + 1]
            if first:
                t = level[i] / degree
                coeff[:-1] += (degree - j) * t * ((a - knots[i]) / first)
                coeff[1:] += (j + 1) * t * ((b - knots[i]) / first)
            if last:
                t = level[i + 1] / degree
                coeff[:-1] += (degree - j) * t * ((knots[i + degree + 1] - a) / last)
                coeff[1:] += (j + 1) * t * ((knots[i + degree + 1] - b) / last)
            result.append(coeff)
        level = result
    return level[0]


def extraction(keys, factors, cell):
    return np.array(
        [
            factors[key]
            * np.outer(
                extract_1d(key[0], cell.u0, cell.u1), extract_1d(key[1], cell.v0, cell.v1)
            ).ravel()
            for key in keys
        ]
    )


class Layout:
    def __init__(self, mesh, factors, degrees, previous=None):
        self.mesh = mesh
        self.factors = factors
        self.cell_ids = {c: i for i, c in enumerate(mesh.cells)}
        self.index = (
            previous.index
            if previous and previous.mesh.cells == mesh.cells
            else CellIndex(mesh.cells)
        )
        # Every new cell is contained in one previous cell. Its surviving
        # basis functions cover the entire new cell as well.
        if previous:
            supports = []
            for cell in mesh.cells:
                parent = previous.cell_ids.get(cell)
                if parent is None:
                    # A midpoint can round to the far edge for adjacent float knots.
                    parent = previous.index.scalar(cell.u0, cell.v0, "++", mesh.domain)
                supports.append([k for k in previous.support[parent] if k in factors])
            for key in factors.keys() - previous.factors.keys():
                u, v = key
                for i in self.index.overlapping((u[0], u[-1], v[0], v[-1])):
                    supports[i].append(key)
        else:
            # The initial tensor cells are u-major, with v varying fastest.
            supports = [[] for _ in mesh.cells]
            coords_u, coords_v = mesh.coordinates
            nv = len(coords_v) - 1
            for key in factors:
                u, v = key
                for i in range(bisect_left(coords_u, u[0]), bisect_left(coords_u, u[-1])):
                    for j in range(bisect_left(coords_v, v[0]), bisect_left(coords_v, v[-1])):
                        supports[i * nv + j].append(key)
        self.support = [tuple(s) for s in supports]
        self.incident = {k: [] for k in factors}
        for i, keys in enumerate(supports):
            for key in keys:
                self.incident[key].append(i)
        self.count = (degrees[0] + 1) * (degrees[1] + 1)
        self.peak = max(map(len, supports))
        self.matrices = {}

    def matrix(self, i):
        if i not in self.matrices:
            self.matrices[i] = extraction(self.support[i], self.factors, self.mesh.cells[i])
        return self.matrices[i]
