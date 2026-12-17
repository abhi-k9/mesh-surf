"""Direct manipulation of rational surfaces with fixed positive weights."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ._blocks import matrix_blocks
from ._chart_coarsen import compact_motion_bound
from ._clearance import clearance
from ._collision_limit import limit_collisions
from ._collisions import (
    CollisionCheck,
    _indexed_parts,
    check_collisions,
    validate_scope,
)
from ._curvature import principal_curvatures, shape_operator
from ._lr import RefinementError
from ._motion import (
    area_ratio,
    build_displacement,
    build_endpoint,
    displacement,
    fold_sample,
    panel_motion_bound,
    preview,
    windows,
)
from ._motion_bounds import MotionCheck, check_motion, limit_motion
from ._spatial import count, roots
from ._strain import deformation
from ._support import WindowIndex
from ._sweep import checked_range, sweeps, time_range
from .panel import SplinePanel
from .spline_mesh import SplineMesh


@dataclass(frozen=True, eq=False)
class PointMove:
    """A preview of Euclidean control displacements, keyed by stable ID."""

    motions: tuple
    deviation_bound: float
    residual: float
    residuals: tuple[float, ...]
    rank: int
    _owner: object = field(repr=False)
    _revision: object = field(repr=False)
    _updates: tuple = field(repr=False)
    _rows: tuple = field(repr=False)
    _requested: np.ndarray = field(repr=False)

    @property
    def stale(self):
        return self._owner._revision is not self._revision

    @cached_property
    def _endpoint(self):
        # Each scaled trial is a new plan and owns its geometry caches.
        return build_endpoint(self)

    @cached_property
    def _offset_field(self):
        return build_displacement(self)

    def scaled(self, fraction):
        """Produce a new preview at a fraction of this straight drag."""
        if self.stale:
            raise ValueError("stale point move")
        if np.ndim(fraction) or np.iscomplexobj(fraction) or not 0 <= float(fraction) <= 1:
            raise ValueError("fraction must be a scalar in [0,1]")
        factor = float(fraction)
        if factor == 1:
            return self
        ids = [i for i, _ in self.motions]
        delta = (factor * np.asarray(d) for _, d in self.motions)
        return _preview(self._owner, ids, delta, self._rows, factor * self._requested, self.rank)

    def offset(self, *args, side="++"):
        """XYZ offset at broadcast sites without subtracting world positions."""
        return displacement(self).point(*args, side=side)

    def offset_at(self, *site):
        """Predict the displacement at any scalar site before committing."""
        if self.stale:
            raise ValueError("stale point move")
        row = self._owner.basis(*site)
        return _offset(row, self._by_control)

    @cached_property
    def _by_control(self):
        return dict(self.motions)

    def point(self, *args, side="++"):
        """Proposed position at scalar or broadcast native sites."""
        return preview(self).point(*args, side=side)

    def normal(self, *args, side="++"):
        """Proposed oriented normal, including the limiting normal at a pole."""
        return preview(self).normal(*args, side=side)

    def frame(self, *args, side="++"):
        """Proposed point, partials and unit normal at scalar or broadcast sites."""
        return preview(self).frame(*args, side=side)

    def tangent_frame(self, *args, side="++"):
        """Evaluate proposed tangent planes including oriented cubic spokes."""
        return preview(self).tangent_frame(*args, side=side)

    def derivatives(self, *args, side="++"):
        """Evaluate the full proposed jet before committing."""
        return preview(self).derivatives(*args, side=side)

    def principal_curvatures(self, *args, side="++"):
        """Signed principal curvatures of the proposed surface."""
        return principal_curvatures(self.derivatives(*args, side=side))

    def diagnostics(self, *args, offset=0.0, reference_normal=None, side="++"):
        """Endpoint differential diagnostics at regular or degenerate samples."""
        return preview(self).diagnostics(
            *args, offset=offset, reference_normal=reference_normal, side=side
        )

    def shape_operator(self, *args, side="++"):
        """Proposed shape operator in world coordinates."""
        return shape_operator(self.derivatives(*args, side=side))

    def normal_rotation(self, *args, side="++"):
        """Endpoint normal angle in radians at corresponding scalar or array sites."""
        if self.stale:
            raise ValueError("stale point move")
        a = self._owner.normal(*args, side=side)
        b = self.normal(*args, side=side)
        return np.arctan2(np.hypot.reduce(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))

    def deformation(self, *args, fraction=1.0, side="++", allow_poles=False):
        """Physical tangent mapping and principal length ratios at a drag fraction."""
        return deformation(self, args, side, allow_poles, fraction)

    def area_ratio(self, *args, fraction=1.0, side="++", allow_poles=False):
        """Unsigned area ratio on the rounded plan at a scalar drag fraction."""
        return area_ratio(self, args, side, allow_poles, fraction)

    def fold_sample(self, *args, side="++", allow_poles=False):
        """Minimum projected area ratio during linear control motion at given sites."""
        if self.stale:
            raise ValueError("stale point move")
        return fold_sample(self, args, side, allow_poles)

    def affected_charts(self):
        """Sorted chart IDs for mesh redraw, or None on a panel."""
        if self.stale:
            raise ValueError("stale point move")
        if isinstance(self._owner, SplinePanel):
            return None
        return tuple(sorted({f for i, _ in self._updates for f in self._owner.control_charts(i)}))

    def affected_windows(self):
        """Cover all possible changes using closed rectangles in native coordinates."""
        if self.stale:
            raise ValueError("stale point move")
        return self._windows

    @cached_property
    def _windows(self):
        return windows(self._owner, self._updates)

    def offset_derivatives(self, *args, side="++"):
        """Displacement and changes in all first and second native partials."""
        return displacement(self).derivatives(*args, side=side)

    @checked_range
    def swept_bounds(
        self, *, affected_only=False, depth=0, self_index=None, interval=(0.0, 1.0), max_boxes=None
    ):
        """World boxes covering each native region throughout a straight drag."""
        frame = self._owner._origin
        validate_scope(self, affected_only, None, self_index)
        depth = count(depth, "depth")
        interval = time_range(interval)
        limit = None if max_boxes is None else count(max_boxes, "max_boxes")
        boxes = []
        parts = (
            sweeps(self, frame, moving_only=affected_only)
            if self_index is None
            else _indexed_parts(self, frame, self_index)[0]
        )
        for p in parts:
            stack = [p]
            while stack:
                if limit is not None and len(boxes) + len(stack) > limit:
                    raise RefinementError("swept bounds exceed max_boxes")
                part = stack.pop()
                if part.start.depth < depth and part.children:
                    stack.extend(reversed(part.children))
                else:
                    boxes.append(part.box(frame, interval))
        return tuple(boxes)

    def check_collisions(
        self,
        *,
        tolerance=1e-8,
        max_pairs=20000,
        max_depth=0,
        max_probes=0,
        max_coefficient_boxes=None,
        affected_only=False,
        against=None,
        include_neighbors=False,
        time_depth=0,
        self_index=None,
    ):
        """Screen for nonlocal self-contact or collision with another spline.

        For affected_only self checks, self_index can reuse a full
        CollisionIndex of the unedited surface across many previews.
        """
        return check_collisions(
            self,
            tolerance,
            max_pairs,
            max_depth,
            max_probes,
            affected_only,
            against,
            include_neighbors=include_neighbors,
            time_depth=time_depth,
            self_index=self_index,
        )

    def clearance(
        self,
        against=None,
        *,
        max_pairs=2000,
        max_depth=0,
        max_gap=1e-8,
        affected_only=False,
        self_index=None,
    ):
        """Bracket nonlocal self-clearance or closest approach to another spline."""
        if isinstance(against, PointMove):
            return clearance(
                self,
                against._owner,
                against,
                max_pairs,
                max_depth,
                max_gap,
                affected_only,
                self_index,
            )
        return clearance(
            self, against, None, max_pairs, max_depth, max_gap, affected_only, self_index
        )

    def check_pair(self, other, *, tolerance=1e-8, max_pairs=20000, max_depth=0, max_probes=0):
        """Screen two distinct moving surfaces at synchronized drag fractions."""
        if not isinstance(other, PointMove):
            raise TypeError("expected a second point move")
        return check_collisions(
            self, tolerance, max_pairs, max_depth, max_probes, False, other._owner, other
        )

    def limit_collisions(self, *, steps=8, motion_limits=None, **options):
        """Bisect until a checked prefix is found or the step budget runs out."""
        return limit_collisions(self, steps, None, motion_limits=motion_limits, **options)

    def limit_pair(
        self, other, *, steps=8, first_motion_limits=None, second_motion_limits=None, **options
    ):
        """Limit two synchronized moves to the same checked drag fraction."""
        if not isinstance(other, PointMove):
            raise TypeError("expected a second point move")
        return limit_collisions(
            self,
            steps,
            other,
            motion_limits=first_motion_limits,
            partner_motion_limits=second_motion_limits,
            **options,
        )

    def check_region(self, *args, offset=0.0, reference_normal=None, max_depth=6):
        """Check a proposed panel or chart at the drag endpoint only."""
        return preview(self).check_region(
            *args, offset=offset, reference_normal=reference_normal, max_depth=max_depth
        )

    def check_motion(
        self,
        *,
        max_angle=np.pi / 2,
        min_area_ratio=0.0,
        max_depth=0,
        max_boxes=4096,
        max_probes=0,
        max_coefficient_boxes=None,
        allow_poles=False,
        split_profiles=False,
        tighten=False,
        motion_index=None,
        keep_regions=False,
        min_depth=0,
        max_area_ratio=None,
        min_stretch=None,
        max_stretch=None,
        max_anisotropy=None,
    ):
        """Enclose normal turn and projected area on affected windows.

        Set split_profiles to start at active compact knot spans when
        they fit max_boxes. Adaptive depth then counts further splits.
        Set max_coefficient_boxes to zero for interval checks alone or a
        positive integer to cap polynomial attempts in this preview.
        With tighten, try additional analytic bounds even on passing
        cells. Use min_depth for extra splits and keep_regions for leaf bounds.
        """
        return check_motion(
            self,
            {},
            max_angle,
            min_area_ratio,
            max_depth,
            max_boxes,
            max_probes,
            allow_poles,
            split_profiles,
            max_coefficient_boxes=max_coefficient_boxes,
            tighten=tighten,
            motion_index=motion_index,
            keep_regions=keep_regions,
            min_depth=min_depth,
            max_area_ratio=max_area_ratio,
            min_stretch=min_stretch,
            max_stretch=max_stretch,
            max_anisotropy=max_anisotropy,
        )

    def limit_motion(self, *, steps=8, initial_fraction=None, **options):
        """Check a full drag, then try an optional interior hint before bisection."""
        return limit_motion(self, steps, initial_fraction=initial_fraction, **options)

    def position_bound(self):
        """Tighten control travel using local displacement coefficients."""
        if self.stale:
            raise ValueError("stale point move")
        if isinstance(self._owner, SplineMesh):
            bound = compact_motion_bound(self._owner, self._updates, self.deviation_bound)
            if bound < self.deviation_bound or not self._updates:
                return bound
            # Enclose the combined displacement, including changes to
            # donor blends. Outside the support the offset is identically zero.
            support = WindowIndex(self._owner, self.affected_windows())
            charts = sorted({f for f, _ in support.sectors})
            peak = 0.0
            for piece in roots(displacement(self), charts, support=support):
                envelope = np.maximum(abs(piece.lo), abs(piece.hi))
                peak = max(peak, float(np.hypot.reduce(envelope, axis=1).max()))
                if peak >= bound:
                    return bound
            return peak
        return panel_motion_bound(self._owner, self._updates, self.deviation_bound)

    def apply(
        self,
        *,
        max_motion=None,
        max_residual=None,
        max_deviation=None,
        guard=None,
        collision_guard=None,
    ):
        """Commit the checked homogeneous rows and return moved control IDs."""
        self._validate(
            max_motion=max_motion,
            max_residual=max_residual,
            max_deviation=max_deviation,
            guard=guard,
            collision_guard=collision_guard,
        )
        return self._commit()

    def apply_pair(self, other, *, check, first_limits=None, second_limits=None):
        """Validate synchronized travel and both sets of limits before either write."""
        if (
            not isinstance(check, CollisionCheck)
            or not check.paired
            or not check.covers(self, other)
        ):
            raise ValueError("expected a current collision check for this pair")
        if not check.clear:
            raise RefinementError("paired collision check failed")
        self._validate(**({} if first_limits is None else first_limits))
        other._validate(**({} if second_limits is None else second_limits))
        if not check.covers(self, other):
            raise ValueError("stale pair of point moves")
        return self._commit(), other._commit()

    def _validate(
        self,
        *,
        max_motion=None,
        max_residual=None,
        max_deviation=None,
        guard=None,
        collision_guard=None,
    ):
        if self.stale:
            raise ValueError("stale point move")
        if guard is not None:
            if not isinstance(guard, MotionCheck) or not guard.covers(self):
                raise ValueError("expected a motion check for this preview")
            if not guard.clear:
                reason = guard.witness.reason if guard.witness else "unconfirmed"
                raise RefinementError(f"motion check failed ({reason})")
        if collision_guard is not None:
            checks = (
                collision_guard
                if isinstance(collision_guard, (tuple, list))
                else (collision_guard,)
            )
            if not checks:
                raise ValueError("expected at least one collision check")
            for check in checks:
                if not isinstance(check, CollisionCheck) or not check.covers(self):
                    raise ValueError("expected a collision check for this preview")
                if not check.clear:
                    reason = "contact" if check.witnesses else "unconfirmed"
                    raise RefinementError(f"collision check failed ({reason})")
        if max_residual is not None and np.ndim(max_residual):
            limits = np.asarray(max_residual, dtype=float)
            if (
                limits.shape != (len(self.residuals),)
                or not np.isfinite(limits).all()
                or (limits < 0).any()
            ):
                raise ValueError("expected a finite nonnegative max_residual per constraint")
            failed = np.flatnonzero(self.residuals > limits)
            if len(failed):
                raise RefinementError(f"max_residual exceeded at constraint {failed[0]}")
            max_residual = None
        for name, limit, value in (
            ("max_motion", max_motion, self.deviation_bound),
            ("max_residual", max_residual, self.residual),
            (
                "max_deviation",
                max_deviation,
                self.position_bound() if max_deviation is not None else None,
            ),
        ):
            if limit is None:
                continue
            limit = float(limit)
            if not np.isfinite(limit) or limit < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if value > limit:
                raise RefinementError(f"{name} exceeded by point move ({value:.8g} > {limit:g})")

    def _commit(self):
        for key, h in self._updates:
            self._owner._update(key, h)
        return tuple(i for i, _ in self.motions)


def _offset(row, actual):
    return sum((b * np.asarray(actual[i]) for i, b in row.items() if i in actual), np.zeros(3))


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
    achieved = np.array([_offset(row, actual) for row in rows])
    errors = np.hypot.reduce(achieved - requested, axis=1)
    residual = float(errors.max())
    if not np.isfinite(residual) or not np.isfinite(bound):
        raise RefinementError("point move exceeds floating-point range")
    return PointMove(
        tuple(motions),
        bound,
        residual,
        tuple(map(float, errors)),
        rank,
        surface,
        surface._revision,
        tuple(updates),
        tuple(rows),
        requested.copy(),
    )


def plan_point_move(surface, site, target, *, controls=None, relative=False, stiffness=None):
    """Move a point to target with minimum weighted squared control movement.

    A site is (chart,u,v) for a connected cage or (u,v) for a panel.
    Restrict the available degrees of freedom with an iterable of control IDs.
    """
    return plan_point_moves(
        surface, [site], [target], controls=controls, relative=relative, stiffness=stiffness
    )


class _Block:
    """Reusable inverse of one row-scaled constraint matrix."""

    def __init__(self, indices, ids, matrix, cost):
        self.indices = indices
        self.ids = ids
        self.rank = 0
        if not ids:
            return
        self.freedom = 1 / np.sqrt([cost.get(i, 1.0) for i in ids])
        weighted = matrix * self.freedom
        self.scale = np.max(abs(weighted), axis=1, keepdims=True)
        if np.any(self.scale <= 0):
            raise RefinementError("constraint influence below numerical resolution")
        a = self.matrix = weighted / self.scale
        if len(a) == 1:
            self.inverse = a.T / (a[0] @ a[0])
            self.rank = 1
        else:
            u, s, vh = np.linalg.svd(a, full_matrices=False)
            r = self.rank = int(np.sum(s > s[0] * max(a.shape) * np.finfo(float).eps))
            self.inverse = (vh[:r].T / s[:r]) @ u[:, :r].T

    def solve(self, delta, moves):
        d = delta[self.indices]
        if not self.ids:
            if np.any(d):
                raise RefinementError("no selected control influences a moving point")
            return
        rhs = d / self.scale
        motion = self.inverse @ rhs
        # Solve the three coordinates independently. A large displacement
        # on one axis must not mask an inconsistent request on another.
        miss = np.max(abs(self.matrix @ motion - rhs), axis=0)
        scale = np.max(abs(rhs), axis=0)
        if np.any(miss > 1e-10 * scale):
            raise RefinementError("incompatible or ill-conditioned point constraints")
        moves.update(zip(self.ids, motion * self.freedom[:, None]))


class _LinearEditor:
    """Solve vector constraints on sparse scalar control rows."""

    def __init__(self, surface, rows, controls, stiffness):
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
        self._surface = surface
        self._rows = rows
        self._ids = ids
        self._revision = surface._revision
        self._points = None
        try:
            self._blocks = [
                _Block(indices, block, coeff.T, cost)
                for indices, block, coeff in matrix_blocks(dict(enumerate(rows)))
            ]
        except np.linalg.LinAlgError as exc:
            raise RefinementError("point constraint factorization failed") from exc

    @property
    def stale(self):
        return self._surface._revision is not self._revision

    @property
    def rank(self):
        return sum(b.rank for b in self._blocks)

    def plan(self, targets, *, relative=False):
        """Propose one XYZ target or relative displacement per site."""
        if self.stale:
            raise ValueError("stale point editor")
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (len(self._rows), 3) or not np.isfinite(targets).all():
            raise ValueError("expected one finite target 3-vector per site")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if not relative and self._points is None:
                    self._points = self._initial_targets()
                delta = targets if relative else targets - self._points
                moves = {}
                for block in self._blocks:
                    block.solve(delta, moves)
                return _preview(
                    self._surface,
                    self._ids,
                    (moves[i] for i in self._ids),
                    self._rows,
                    delta,
                    self.rank,
                )
        except FloatingPointError as exc:
            raise RefinementError("point move exceeds floating-point range") from exc


class PointEditor(_LinearEditor):
    """Prepare fixed surface sites once for repeated drag previews.

    Each preview starts at the original control positions. Committing a
    move or editing the surface in another way expires this editor.
    """

    def __init__(self, surface, sites, *, controls=None, stiffness=None):
        if not isinstance(surface, (SplineMesh, SplinePanel)):
            raise TypeError("expected a SplineMesh or SplinePanel")
        sites = [tuple(site) for site in sites]
        width = 3 if isinstance(surface, SplineMesh) else 2
        if not sites or any(len(site) != width or any(np.ndim(x) for x in site) for site in sites):
            raise ValueError("expected one or more scalar surface sites")
        rows = [surface.basis(*site) for site in sites]
        self._sites = sites
        self._normals = {}
        super().__init__(surface, rows, controls, stiffness)

    def _initial_targets(self):
        return np.array([self._surface.point(*site) for site in self._sites])

    def plan_normal(self, distances, *, side="++"):
        """Move along starting unit normals. Zero distances pin sites."""
        if self.stale:
            raise ValueError("stale point editor")
        if side not in ("++", "+-", "-+", "--"):
            raise ValueError("invalid normal side")
        distances = np.asarray(distances, dtype=float)
        if distances.shape != (len(self._sites),) or not np.isfinite(distances).all():
            raise ValueError("expected one finite distance per site")
        targets = np.zeros((len(distances), 3))
        for i in np.flatnonzero(distances):
            key = i, side
            if key not in self._normals:
                self._normals[key] = self._surface.normal(*self._sites[i], side=side)
            targets[i] = distances[i] * self._normals[key]
        return self.plan(targets, relative=True)


def plan_point_moves(surface, sites, targets, *, controls=None, relative=False, stiffness=None):
    """Simultaneously move several points. A zero relative vector pins a point."""
    editor = PointEditor(surface, sites, controls=controls, stiffness=stiffness)
    return editor.plan(targets, relative=relative)


def plan_control_moves(surface, targets, *, relative=False):
    """Preview a mapping of control IDs to XYZ positions or increments.

    All other controls and all weights stay fixed. Positions are converted
    in the local model frame before forming a displacement.
    """
    if not isinstance(surface, (SplineMesh, SplinePanel)):
        raise TypeError("expected a SplineMesh or SplinePanel")
    targets = dict(targets)
    if not targets:
        raise ValueError("expected at least one control")
    deltas = np.array(list(targets.values()), dtype=float)
    if deltas.shape != (len(targets), 3) or not np.isfinite(deltas).all():
        raise ValueError("expected one finite XYZ vector per control")
    rows = [{i: 1.0} for i in targets]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i, d in zip(targets, deltas):
                h = surface._values[_key(surface, i)]
                if not relative:
                    d -= surface._origin
                    d -= h[:3] / h[3]
            return _preview(surface, targets, deltas, rows, deltas, len(rows))
    except FloatingPointError as exc:
        raise RefinementError("control move exceeds floating-point range") from exc
