"""Direct manipulation of rational surfaces with fixed positive weights."""

from dataclasses import dataclass, field

import numpy as np

from ._lr import RefinementError
from .panel import SplinePanel
from .spline_mesh import SplineMesh


@dataclass(frozen=True, eq=False)
class PointMove:
    """A preview of Euclidean control displacements, keyed by stable ID."""

    motions: tuple
    deviation_bound: float
    residual: float
    _owner: object = field(repr=False)
    _revision: object = field(repr=False)
    _updates: tuple = field(repr=False)

    @property
    def stale(self):
        return self._owner._revision is not self._revision

    def apply(self):
        """Commit the checked homogeneous rows and return moved control IDs."""
        if self.stale:
            raise ValueError("stale point move")
        for key, h in self._updates:
            self._owner._update(key, h)
        return tuple(i for i, _ in self.motions)


def _key(surface, i):
    if isinstance(surface, SplineMesh):
        return surface._control(i)
    return surface._key(i)


@np.errstate(over="raise", divide="raise", invalid="raise")
def _preview(surface, ids, displacements, rows, requested):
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
    return PointMove(tuple(motions), bound, residual, surface, surface._revision, tuple(updates))


def plan_point_move(surface, site, target, *, controls=None, relative=False):
    """Move a point to target with minimum summed squared control movement.

    A site is (chart,u,v) for a connected cage or (u,v) for a panel.
    Restrict the available degrees of freedom with an iterable of control IDs.
    """
    if not isinstance(surface, (SplineMesh, SplinePanel)):
        raise TypeError("expected a SplineMesh or SplinePanel")
    site = tuple(site)
    if len(site) != (3 if isinstance(surface, SplineMesh) else 2) or any(np.ndim(x) for x in site):
        raise ValueError("expected one scalar surface site")
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be a finite 3-vector")
    basis = surface.basis(*site)
    if controls is not None:
        selected = set(controls)
        for i in selected:
            _key(surface, i)
        basis = {i: b for i, b in basis.items() if i in selected}
    if not basis:
        raise RefinementError("no selected control influences the point")
    b = np.array(list(basis.values()))
    # Scale first so even a weak but usable subset can be selected.
    scale = abs(b).max()
    b /= scale
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = target if relative else target - surface.point(*site)
            displacement = b[:, None] * (delta / scale) / (b @ b)
            return _preview(surface, basis, displacement, [basis], delta[None, :])
    except FloatingPointError as exc:
        raise RefinementError("point move exceeds floating-point range") from exc
