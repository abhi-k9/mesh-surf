"""Flat LR knot meshes, local tensor-product basis splitting and Bézier extraction."""

from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from heapq import merge
from itertools import pairwise, product
from typing import NamedTuple

import numpy as np


class RefinementError(ValueError):
    """A proposed edit cannot produce a valid, independently editable cage."""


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
            (d, x): ((*domain.span(1 - d), count),)
            for d, knots in enumerate((ku, kv))
            for x, count in Counter(knots).items()
        }
        cells = (Cell(*u, *v) for u, v in product(spans(ku), spans(kv)))
        return cls(domain, lines, cells)

    def edit(self, line):
        d, x, lo, hi, target = line
        for y in (lo, hi):
            if not any(a <= x <= b for a, b, _ in self.lines.get((1 - d, y), ())):
                raise ValueError("each segment end must meet a transverse mesh line")
        old = self.lines.get((d, x), ())
        if not target and not minimum_order(old, lo, hi):
            raise RefinementError("removal needs an existing segment across the entire span")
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
        lines = self.lines.copy()
        if new:
            lines[d, x] = tuple(new)
        else:
            del lines[d, x]
        if not target:
            return KnotMesh(self.domain, lines, self._merge_cells(line, new)), True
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
        return KnotMesh(self.domain, lines, cells), raising_smoothness

    def _merge_cells(self, line, remaining):
        """Join matching rectangles. An incident T must keep its supporting line."""
        d, x, lo, hi, _ = line
        for y in self.coordinates[1 - d]:
            if (
                lo <= y <= hi
                and not any(a <= y <= b for a, b, _ in remaining)
                and any(x in (a, b) for a, b, _ in self.lines[1 - d, y])
            ):
                raise RefinementError("removal would leave a transverse segment unsupported")
        left, right = {}, {}
        cells = []
        for cell in self.cells:
            a, b = cell.span(d)
            c, e = cell.span(1 - d)
            if lo <= c and e <= hi and x in (a, b):
                if b == x:
                    left[c, e] = a
                else:
                    right[c, e] = b
            else:
                cells.append(cell)
        if not left or left.keys() != right.keys():
            raise RefinementError("removal needs matching cells on both sides")
        for (c, e), a in left.items():
            b = right[c, e]
            cells.append(Cell(a, b, c, e) if d == 0 else Cell(c, e, a, b))
        return cells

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


def extensions(mesh, line, cursor=None):
    """Yield possible transverse spans in increasing length and cursor distance."""
    d, x, lo, hi, _ = line
    endpoints = [
        y for y in mesh.coordinates[1 - d] if any(a <= x <= b for a, b, _ in mesh.lines[1 - d, y])
    ]
    lower, upper = mesh.domain.span(1 - d)
    left = [a for a in reversed(endpoints) if a <= lo and (a != cursor or a == lower)]
    right = [b for b in endpoints if b >= hi and (b != cursor or b == upper)]

    # Merge by increasing length without materializing every endpoint pair.
    def from_left(a):
        for b in right:
            distance = 0 if cursor is None else abs((cursor - a) - (b - cursor))
            yield b - a, distance, a, b

    for _, _, a, b in merge(*(from_left(a) for a in left)):
        yield a, b


class CellIndex:
    """Bounded interval table with a bounding-box tree for sparse layouts."""

    def __init__(self, cells):
        self.bounds = np.asarray(cells, dtype=float)
        # A bounded lookup table is much faster for batches on mildly irregular
        # panels. Sparse T-meshes stay on the bounding-box index.
        self.axes = tuple(np.unique(self.bounds[:, d : d + 2]) for d in (0, 2))
        nu, nv = (len(x) - 1 for x in self.axes)
        self.table = None
        if nu * nv <= 4 * len(cells):
            self.table = np.empty((nu, nv), dtype=np.intp)
            us, vs = (
                np.searchsorted(x, self.bounds[:, d : d + 2]) for x, d in zip(self.axes, (0, 2))
            )
            self.table[us[:, 0], vs[:, 0]] = np.arange(len(cells))
            large = (us[:, 1] - us[:, 0] > 1) | (vs[:, 1] - vs[:, 0] > 1)
            for i in np.flatnonzero(large):
                a, b = us[i]
                c, d = vs[i]
                self.table[a:b, c:d] = i
        else:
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
        if self.table is not None:
            a, b = self.axes
            us = slice(bisect_right(a, u) - 1, bisect_left(a, U))
            vs = slice(bisect_right(b, v) - 1, bisect_left(b, V))
            yield from np.unique(self.table[us, vs])
            return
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

        if self.table is not None:
            if not (domain.u0 <= u <= domain.u1 and domain.v0 <= v <= domain.v1):
                raise ValueError("parameter lies outside the panel domain")
            i = (bisect_right if plus_u else bisect_left)(self.axes[0], u) - 1
            j = (bisect_right if plus_v else bisect_left)(self.axes[1], v) - 1
            return self.table[i, j]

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
        if self.table is not None:

            def indices(axis, values, sign):
                if not np.all((axis[0] <= values) & (values <= axis[-1])):
                    raise ValueError("parameter lies outside the panel domain")
                ix = np.searchsorted(axis, values, side="right" if sign == "+" else "left")
                return np.clip(ix - 1, 0, len(axis) - 2)

            return self.table[indices(self.axes[0], u, side[0]), indices(self.axes[1], v, side[1])]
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
def extract_1d(knots, a, b, order=0):
    """Bernstein coefficients of one B-spline or its knot-coordinate derivative."""
    if order:
        # Differentiate before restricting to a narrow interval. The relevant
        # denominators are knot differences on the parent B-spline support.
        p = len(knots) - 2
        coeff = np.zeros(p + 1 - order)
        if b <= knots[-2] and knots[-2] > knots[0]:
            coeff += p / (knots[-2] - knots[0]) * extract_1d(knots[:-1], a, b, order - 1)
        if a >= knots[1] and knots[-1] > knots[1]:
            coeff -= p / (knots[-1] - knots[1]) * extract_1d(knots[1:], a, b, order - 1)
        return coeff
    level = [np.array([float(left <= a and b <= right)]) for left, right in pairwise(knots)]
    for degree in range(1, len(knots) - 1):
        result = []
        j = np.arange(degree)
        for i in range(len(level) - 1):
            coeff = np.zeros(degree + 1)
            first = knots[i + degree] - knots[i]
            last = knots[i + degree + 1] - knots[i + 1]
            if first and knots[i] <= a and b <= knots[i + degree]:
                t = level[i] / degree
                coeff[:-1] += (degree - j) * t * ((a - knots[i]) / first)
                coeff[1:] += (j + 1) * t * ((b - knots[i]) / first)
            if last and knots[i + 1] <= a and b <= knots[i + degree + 1]:
                t = level[i + 1] / degree
                coeff[:-1] += (degree - j) * t * ((knots[i + degree + 1] - a) / last)
                coeff[1:] += (j + 1) * t * ((knots[i + degree + 1] - b) / last)
            result.append(coeff)
        level = result
    return level[0]


def extraction(keys, factors, cell, du=0, dv=0):
    u = np.array([extract_1d(k[0], cell.u0, cell.u1, du) for k in keys])
    v = np.array([extract_1d(k[1], cell.v0, cell.v1, dv) for k in keys])
    scales = np.array([factors[k] for k in keys])
    return np.einsum("i,ij,ik->ijk", scales, u, v).reshape(len(keys), -1)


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
        self.count = (degrees[0] + 1) * (degrees[1] + 1)
        self.matrices = {}
        if previous is None:
            self.support = self._tensor_support()
            self.changed = frozenset()
        else:
            self.support, self.changed = self._update_support(previous)
        self.peak = max(map(len, self.support))

    def _tensor_support(self):
        # The initial tensor cells are u-major, with v varying fastest.
        supports = [[] for _ in self.mesh.cells]
        coords_u, coords_v = self.mesh.coordinates
        nv = len(coords_v) - 1
        for key in self.factors:
            u, v = key
            for i in range(bisect_left(coords_u, u[0]), bisect_left(coords_u, u[-1])):
                for j in range(bisect_left(coords_v, v[0]), bisect_left(coords_v, v[-1])):
                    supports[i * nv + j].append(key)
        return [tuple(keys) for keys in supports]

    def incident(self, key):
        u, v = key
        return self.index.overlapping((u[0], u[-1], v[0], v[-1]))

    def _update_support(self, previous):
        changed = set()
        for k, scale in previous.factors.items():
            if self.factors.get(k) != scale:
                changed.update(self.incident(k))
        additions = {}
        for k in self.factors:
            if k not in previous.factors:
                for i in self.incident(k):
                    additions.setdefault(i, []).append(k)
                    changed.add(i)

        supports = []
        for i, cell in enumerate(self.mesh.cells):
            parent = previous.cell_ids.get(cell)
            if parent is None:
                # Surviving keys at the lower left cover the whole split or
                # merged cell. Midpoints may round to the far edge on tiny spans.
                parent = previous.index.scalar(cell.u0, cell.v0, "++", self.mesh.domain)
                changed.add(i)
            if i in changed:
                kept = tuple(k for k in previous.support[parent] if k in self.factors)
                supports.append(kept + tuple(additions.get(i, ())))
            else:
                supports.append(previous.support[parent])
                if parent in previous.matrices:
                    self.matrices[i] = previous.matrices[parent]
        return supports, frozenset(changed)

    def check_continuity(self, line):
        """Verify that declared interior multiplicities are attained by the basis."""
        # Smoothing can leave two short fragments at an existing crease.
        # Each fragment still needs a basis function carrying its full knot order.
        touched = {i for i, c in enumerate(self.mesh.cells) if c[2 * line.axis] == line.value}
        for i in touched | self.changed:
            cell = self.mesh.cells[i]
            for d in (0, 1):
                x = cell.span(d)[0]
                if x == self.mesh.domain.span(d)[0]:
                    continue
                pieces = self.mesh.lines[d, x]
                m = minimum_order(pieces, *cell.span(1 - d))
                if not any(key[d].count(x) == m for key in self.support[i]):
                    raise RefinementError(
                        "edit would leave a segment too short to support its declared continuity"
                    )

    def matrix(self, i):
        if i not in self.matrices:
            self.matrices[i] = extraction(self.support[i], self.factors, self.mesh.cells[i])
        return self.matrices[i]
