"""Select a checked prefix of a fixed-weight edit."""

from dataclasses import dataclass, replace
from math import floor

from ._collisions import CollisionCheck, CollisionIndex
from ._motion_bounds import MotionBudget, MotionCheck
from ._spatial import common_frame, count


@dataclass(frozen=True)
class CollisionLimit:
    """A confirmed prefix, or a blocked zero if even the initial cage fails."""

    move: object
    check: CollisionCheck
    fraction: float
    rejected_fraction: float | None
    trials: int
    pairs_checked: int
    partner: object = None
    budget_exhausted: bool = False
    motion: MotionCheck | None = None
    partner_motion: MotionCheck | None = None
    boxes_checked: int = 0
    coefficient_boxes: int = 0

    @property
    def clear(self):
        return self.check.clear and self._orientation_clear()

    def _orientation_clear(self):
        return all(x is None or x.clear for x in (self.motion, self.partner_motion))

    def apply(self, **limits):
        """Commit only the checked plans, keeping every selected motion guard."""

        def guarded(options, report):
            if report is None:
                return options
            supplied = {} if options is None else dict(options)
            if "guard" in supplied:
                raise ValueError("motion guard already supplied by search")
            return {**supplied, "guard": report}

        if self.partner is not None:
            limits["first_limits"] = guarded(limits.get("first_limits"), self.motion)
            limits["second_limits"] = guarded(limits.get("second_limits"), self.partner_motion)
            return self.move.apply_pair(self.partner, check=self.check, **limits)
        return self.move.apply(collision_guard=self.check, **guarded(limits, self.motion))


def limit_collisions(
    move,
    steps,
    partner=None,
    total_pairs=None,
    total_boxes=None,
    total_coefficient_boxes=None,
    motion_limits=None,
    partner_motion_limits=None,
    **options,
):
    if partner is None and partner_motion_limits is not None:
        raise ValueError("partner motion limits require a paired search")
    steps = count(steps, "steps")

    total = 0
    per_trial = count(options.get("max_pairs", 20000), "max_pairs")
    if total_pairs is not None:
        total_pairs = count(total_pairs, "total_pairs")

    if total_boxes is not None and motion_limits is None and partner_motion_limits is None:
        raise ValueError("total_boxes requires motion limits")
    if (
        total_coefficient_boxes is not None
        and motion_limits is None
        and partner_motion_limits is None
    ):
        raise ValueError("total_coefficient_boxes requires motion limits")
    budget = MotionBudget(total_boxes, total_coefficient_boxes)
    trials = 0

    def test(scale):
        nonlocal trials, total
        if total_pairs is not None:
            options["max_pairs"] = min(per_trial, total_pairs - total)
        first = move.scaled(scale)
        second = partner.scaled(scale) if partner is not None else None
        if second is not None:
            check = first.check_pair(second, **options)
        else:
            check = first.check_collisions(**options)
        local = budget.check(first, motion_limits)
        remote = budget.check(second, partner_motion_limits)
        trials += 1
        total += check.pairs_checked
        return CollisionLimit(
            first,
            check,
            scale,
            None,
            trials,
            total,
            second,
            motion=local,
            partner_motion=remote,
            boxes_checked=budget.checked,
            coefficient_boxes=budget.coefficients,
        )

    full = test(1.0)
    if full.clear:
        return full
    best = test(0.0)
    if not best.clear:
        stopped = budget.blocked or (total == total_pairs and best.check.truncated)
        return replace(best, rejected_fraction=0.0, budget_exhausted=stopped)
    if (
        steps > 1
        and not budget.exhausted
        and total != total_pairs
        and partner is None
        and not full.check.clear
    ):
        fixture = options.get("against")
        if fixture is None:
            if options.get("affected_only") and options.get("self_index") is None:
                options["self_index"] = CollisionIndex(move._owner)
        elif not isinstance(fixture, CollisionIndex):
            options["against"] = CollisionIndex._fixture(
                fixture, common_frame(move._owner, fixture)
            )
    lo, hi = 0.0, 1.0
    stopped = False
    # Probe the dyadic bracket suggested by the full traversal. It is only
    # a hint because a scaled plan rounds the control coordinates anew.
    hints = []
    if steps >= 4 and full._orientation_clear() and full.check.first_possible > 0:
        scale = 1 << min(steps, 52)
        k = floor(full.check.first_possible * scale)
        if 0 < k < scale:
            hints = [k / scale, (k + 1) / scale]
    for _ in range(steps):
        if budget.exhausted or total == total_pairs:
            stopped = True
            break
        if hints and lo < hints[0] < hi:
            mid = hints.pop(0)
        else:
            mid = (lo + hi) * 0.5
        if not lo < mid < hi:
            break
        trial = test(mid)
        if trial.clear:
            lo, best = mid, trial
        else:
            hi = mid
        if hi - lo <= 2.0 ** -min(steps, 1075):
            break
    return replace(
        best,
        rejected_fraction=hi,
        trials=trials,
        pairs_checked=total,
        boxes_checked=budget.checked,
        coefficient_boxes=budget.coefficients,
        budget_exhausted=stopped or budget.blocked,
    )
