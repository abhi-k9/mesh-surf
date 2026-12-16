"""Select a checked prefix of a fixed-weight edit."""

from dataclasses import dataclass, replace
from math import floor

from ._collisions import CollisionCheck
from ._motion_bounds import MotionCheck, check_motion
from ._spatial import count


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

    if total_boxes is not None:
        total_boxes = count(total_boxes, "total_boxes")
        if total_boxes < 1 or (motion_limits is None and partner_motion_limits is None):
            raise ValueError("total_boxes requires a positive count and motion limits")

    trials = 0
    boxes = 0
    # Each owner has its own geometry even when the layouts match.
    first_source, second_source = {}, {}

    out_of_boxes = False

    def orientation(plan, source, limits):
        nonlocal boxes, out_of_boxes
        if limits is None:
            return None
        remaining = None if total_boxes is None else total_boxes - boxes
        r = check_motion(plan, source, _remaining=remaining, **limits)
        boxes += r.boxes_checked
        if (
            remaining is not None
            and remaining < limits.get("max_boxes", 4096)
            and r.budget_exhausted
            and not r.clear
        ):
            out_of_boxes = True
        return r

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
        local = orientation(first, first_source, motion_limits)
        remote = orientation(second, second_source, partner_motion_limits)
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
            boxes_checked=boxes,
        )

    full = test(1.0)
    if full.clear:
        return full
    best = test(0.0)
    if not best.clear:
        stopped = out_of_boxes or (total == total_pairs and best.check.truncated)
        return replace(best, rejected_fraction=0.0, budget_exhausted=stopped)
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
        if out_of_boxes or boxes == total_boxes or total == total_pairs:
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
        boxes_checked=boxes,
        budget_exhausted=stopped or out_of_boxes,
    )
