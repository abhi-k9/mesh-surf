"""Direct manipulation of rational surfaces with fixed positive weights."""

from dataclasses import dataclass, field

import numpy as np

from ._blocks import matrix_blocks
from ._lr import RefinementError
from .panel import SplinePanel
from .spline_mesh import SplineMesh


@dataclass(frozen=True, eq=False)
class PointMove:
    """A preview of Euclidean control displacements, keyed by stable ID."""

    motions: tuple
    deviation_bound: float
    residual: float
    rank: int
    _owner: object = field(repr=False)
    _revision: object = field(repr=False)
    _updates: tuple = field(repr=False)

    @property
    def stale(self):
        return self._owner._revision is not self._revision

    def apply(self, *, max_motion=None, max_residual=None):
        """Commit the checked homogeneous rows and return moved control IDs."""
        if self.stale:
            raise ValueError("stale point move")
        for name, limit, value in (
            ("max_motion", max_motion, self.deviation_bound),
            ("max_residual", max_residual, self.residual),
        ):
            if limit is None:
                continue
            limit = float(limit)
            if not np.isfinite(limit) or limit < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if value > limit:
                raise RefinementError(f"{name} exceeded by point move ({value:.8g} > {limit:g})")
        for key, h in self._updates:
            self._owner._update(key, h)
        return tuple(i for i, _ in self.motions)


def _key(surface, i):
    if isinstance(surface, SplineMesh):
        return surface._control(i)
    return surface._key(i)


@np.errstate(over="raise", divide="raise", invalid="raise")
def _preview(surface, ids, displacements, rows, requested, rank):
    updates = []
    motions = []
    bound = 0.0
    for i, delta in zip(ids, displacements):
        key = _key(surface, i)
        before = surface._values[key]
        after = before.copy()
        after[:3] += delta * before[3]
        if not np.isfinite(after).all():
            raise RefinementError("point move exceeds floating-point range")
        if np.array_equal(before, after):
            continue
        change = (after[:3] - before[:3]) / before[3]
        motions.append((i, tuple(map(float, change))))
        bound = max(bound, float(np.hypot.reduce(change)))
        updates.append((key, after))
    actual = dict(motions)
    achieved = np.array(
        [
            sum((b * np.asarray(actual[i]) for i, b in row.items() if i in actual), np.zeros(3))
            for row in rows
        ]
    )
    residual = float(np.hypot.reduce(achieved - requested, axis=1).max())
    if not np.isfinite(residual) or not np.isfinite(bound):
        raise RefinementError("point move exceeds floating-point range")
    return PointMove(
        tuple(motions), bound, residual, rank, surface, surface._revision, tuple(updates)
    )


def plan_point_move(surface, site, target, *, controls=None, relative=False, stiffness=None):
    """Move a point to target with minimum weighted squared control movement.

    A site is (chart,u,v) for a connected cage or (u,v) for a panel.
    Restrict the available degrees of freedom with an iterable of control IDs.
    """
    return plan_point_moves(
        surface, [site], [target], controls=controls, relative=relative, stiffness=stiffness
    )


def _solve(matrix, delta):
    # Equilibrate rows so weakly coupled but independent constraints survive.
    scale = np.max(abs(matrix), axis=1, keepdims=True)
    scale[scale == 0] = 1
    a = matrix / scale
    rhs = delta / scale
    if len(matrix) == 1:
        return a.T * (rhs / (a[0] @ a[0])), 1
    motion, _, rank, _ = np.linalg.lstsq(a, rhs, rcond=None)
    if np.max(abs(a @ motion - rhs)) > 1e-10 * np.max(abs(rhs)):
        raise RefinementError("incompatible or ill-conditioned point constraints")
    return motion, int(rank)


def plan_point_moves(surface, sites, targets, *, controls=None, relative=False, stiffness=None):
    """Simultaneously move several points. A zero relative vector pins a point."""
    if not isinstance(surface, (SplineMesh, SplinePanel)):
        raise TypeError("expected a SplineMesh or SplinePanel")
    sites = [tuple(site) for site in sites]
    width = 3 if isinstance(surface, SplineMesh) else 2
    if not sites or any(len(site) != width or any(np.ndim(x) for x in site) for site in sites):
        raise ValueError("expected one or more scalar surface sites")
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (len(sites), 3) or not np.isfinite(targets).all():
        raise ValueError("expected one finite target 3-vector per site")
    rows = [surface.basis(*site) for site in sites]
    if controls is not None:
        selected = set(controls)
        for i in selected:
            _key(surface, i)
        rows = [{i: b for i, b in row.items() if i in selected} for row in rows]
    ids = sorted({i for row in rows for i in row})
    if not ids:
        raise RefinementError("no selected control influences the point")
    cost = {} if stiffness is None else dict(stiffness)
    for i, value in cost.items():
        _key(surface, i)
        cost[i] = float(value)
        if not np.isfinite(cost[i]) or cost[i] <= 0:
            raise ValueError("stiffness must be finite and positive")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = (
                targets
                if relative
                else targets - np.array([surface.point(*site) for site in sites])
            )
            moves = {}
            rank = 0
            for indices, block, coeff in matrix_blocks(dict(enumerate(rows))):
                if not block:
                    if np.any(delta[indices]):
                        raise RefinementError("no selected control influences a moving point")
                    continue
                # Solve for sqrt(cost) times displacement in each independent set.
                freedom = 1 / np.sqrt([cost.get(i, 1.0) for i in block])
                motion, r = _solve(coeff.T * freedom, delta[indices])
                moves.update(zip(block, motion * freedom[:, None]))
                rank += r
            return _preview(surface, ids, (moves[i] for i in ids), rows, delta, rank)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise RefinementError("point move exceeds floating-point range") from exc
