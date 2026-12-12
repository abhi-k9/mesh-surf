"""Recover coarser controls by inverting local knot insertion in homogeneous space."""

from collections import defaultdict
from functools import lru_cache
from math import comb

import numpy as np

from ._lr import RefinementError, extraction


def _fit_blocks(columns, target):
    """Solve independent connected components of the sparse insertion map."""
    owners = defaultdict(list)
    for key, entries in columns.items():
        for row in entries:
            owners[row].append(key)

    visited = set()
    for root in columns:
        if root in visited:
            continue
        pending = [root]
        block, rows = [], {}
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            block.append(key)
            for row in columns[key]:
                if row not in rows:
                    rows[row] = len(rows)
                    pending.extend(owners[row])
        matrix = np.zeros((len(rows), len(block)))
        for j, key in enumerate(block):
            for row, factor in columns[key].items():
                matrix[rows[row], j] = factor
        zero = np.zeros(4)
        rhs = np.array([target.get(row, zero) for row in rows])
        # Solve in a local affine frame to avoid fitting a large constant shift.
        anchor = rhs[np.argmax(rhs[:, 3])]
        if anchor[3] <= 0:
            raise RefinementError("unable to reconstruct the control weights")
        origin = anchor[:3] / anchor[3]
        rhs[:, :3] -= origin * rhs[:, 3:]
        # Measure relative homogeneous error. Large weights must not swamp
        # the residual of a nearby light control. Equilibrate the columns too.
        weights = rhs[:, 3:].copy()
        weights[weights == 0] = anchor[3]
        matrix /= weights
        rhs /= weights
        scale = np.max(np.abs(matrix), axis=0)
        matrix /= scale
        fit, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
        fit /= scale[:, None]
        fit[:, :3] += origin * fit[:, 3:]
        if rank != len(block) or not np.isfinite(fit).all() or np.any(fit[:, 3] <= 0):
            raise RefinementError("smoother cage has no usable positive-weight fit")
        yield from zip(block, fit)


def _fit(old, values, new, line):
    # Refining both sides to a common mesh also handles a single request that
    # lowers multiplicity on one interval and raises it on an adjacent one.
    common = old.mesh
    pieces = common.lines[line.axis, line.value]
    if line.multiplicity:
        order = max(m for a, b, m in pieces if a < line.end and line.start < b)
        common, _ = common.edit(line._replace(multiplicity=order))
    fixed = {k: values[k] for k, s in new.factors.items() if old.factors.get(k) == s}
    target = common.split({k: s * values[k] for k, s in old.factors.items() if k not in fixed})
    columns = {k: common.split({k: s}) for k, s in new.factors.items() if k not in fixed}
    fixed.update(_fit_blocks(columns, target))
    return fixed


@lru_cache(maxsize=16)
def _product_indices(p, q):
    """Map each ordered pair of tensor Bernstein functions to its product."""

    def axis(degree):
        indices = np.arange(degree + 1)
        pair = indices[:, None] + indices
        coeff = np.array([comb(degree, i) for i in indices], dtype=float)
        total = np.array([comb(2 * degree, i) for i in range(2 * degree + 1)], dtype=float)
        return pair, np.outer(coeff, coeff) / total[pair]

    u, a = axis(p)
    v, b = axis(q)
    rows = u[:, None, :, None] * (2 * q + 1) + v[None, :, None, :]
    factors = a[:, None, :, None] * b[None, :, None, :]
    return rows.ravel(), factors.ravel()


def _displacement(before, after, degree):
    """Bound the norm of the rational difference over one entire cell."""
    # A common weight scale avoids overflow when multiplying the two weights.
    scale = max(before[:, 3].max(), after[:, 3].max())
    a, b = before / scale, after / scale
    delta = b - a
    if len(a) > 128:
        # Avoid quadratic workspace at high degrees. Bound X' - X - S (W'-W)
        # with the old hull radius and the positive new denominator.
        radius = np.hypot.reduce(a[:, :3] / a[:, 3:], axis=1).max()
        return np.max((np.hypot.reduce(delta[:, :3], axis=1) + radius * abs(delta[:, 3])) / b[:, 3])

    rows, factors = _product_indices(*degree)

    def product(x, y):
        return np.bincount(rows, weights=factors * np.outer(x, y).ravel())

    # (X' W - X W') / (W' W), expressed as one rational surface of
    # double degree. Form the small differences before multiplication.
    den = product(b[:, 3], a[:, 3])
    num = np.array(
        [product(delta[:, j], a[:, 3]) - product(delta[:, 3], a[:, j]) for j in range(3)]
    )
    return np.hypot.reduce(num / den, axis=0).max()


def _net(layout, values, idx, cell):
    keys = layout.support[idx]
    if layout.mesh.cells[idx] == cell:
        matrix = layout.matrix(idx)
    else:
        matrix = extraction(keys, layout.factors, cell)
    return matrix.T @ np.array([values[k] for k in keys])


def coarsen(old, values, new, line, changed, degree):
    candidate = _fit(old, values, new, line)
    bound = required = 0.0
    for i in changed:
        cell = new.mesh.cells[i]
        same = old.cell_ids.get(cell)
        parents = (same,) if same is not None else old.index.overlapping(cell)
        for parent in parents:
            # A removal merges rectangles. Otherwise the new cell is the
            # common subdivision, including mixed multiplicity edits.
            piece = cell if line.multiplicity else old.mesh.cells[parent]
            before = _net(old, values, parent, piece)
            after = _net(new, candidate, i, piece)
            delta = _displacement(before, after, degree)
            if not np.isfinite(delta):
                raise RefinementError("could not bound the change in surface position")
            bound = max(bound, delta)
            scale = np.max(np.abs(before[:, :3] / before[:, 3:]))
            required = max(required, delta - 128 * np.finfo(float).eps * scale)
    return candidate, float(bound), float(required)
