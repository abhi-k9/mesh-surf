"""Select a checked prefix of a fixed-weight edit."""

from dataclasses import dataclass
from math import floor

from ._collisions import CollisionCheck
from ._motion_bounds import MotionCheck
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

    @property
    def clear(self):
        return self.check.clear and (self.motion is None or self.motion.clear)

    def apply(self, **limits):
        """Commit only if the selected move has a clear, current check."""
        if self.partner is not None:
            return self.move.apply_pair(self.partner, check=self.check, **limits)
        if self.motion is not None:
            if "guard" in limits:
                raise ValueError("motion guard already supplied by search")
            limits["guard"] = self.motion
        return self.move.apply(collision_guard=self.check, **limits)


def limit_collisions(move, steps, partner=None, total_pairs=None, motion_limits=None, **options):
    if partner is not None and motion_limits is not None:
        raise ValueError("motion_limits applies to single moves")
    steps = count(steps, "steps")

    total = 0
    per_trial = count(options.get("max_pairs", 20000), "max_pairs")
    if total_pairs is not None:
        total_pairs = count(total_pairs, "total_pairs")

    def test(scale):
        if total_pairs is not None:
            options["max_pairs"] = min(per_trial, total_pairs - total)
        first = move.scaled(scale)
        if partner is not None:
            second = partner.scaled(scale)
            return first, second, first.check_pair(second, **options), None
        local = first.check_motion(**motion_limits) if motion_limits is not None else None
        return first, None, first.check_collisions(**options), local

    _, _, full, initial = test(1.0)
    total = full.pairs_checked
    if full.clear and (initial is None or initial.clear):
        return CollisionLimit(move, full, 1.0, None, 1, total, partner, motion=initial)
    best, other, check, motion = test(0.0)
    total += check.pairs_checked
    exhausted = total_pairs is not None and total == total_pairs
    if not check.clear or (motion is not None and not motion.clear):
        return CollisionLimit(
            best, check, 0.0, 0.0, 2, total, other, exhausted and check.truncated, motion
        )
    lo, hi = 0.0, 1.0
    trials = 2
    stopped = False
    # Probe the dyadic bracket suggested by the full traversal. It is only
    # a hint because a scaled plan rounds the control coordinates anew.
    hints = []
    if steps >= 4 and (initial is None or initial.clear) and full.first_possible > 0:
        scale = 1 << min(steps, 52)
        k = floor(full.first_possible * scale)
        if 0 < k < scale:
            hints = [k / scale, (k + 1) / scale]
    for _ in range(steps):
        if total_pairs is not None and total == total_pairs:
            stopped = True
            break
        if hints and lo < hints[0] < hi:
            mid = hints.pop(0)
        else:
            mid = (lo + hi) * 0.5
        if not lo < mid < hi:
            break
        trial, second, r, local = test(mid)
        total += r.pairs_checked
        trials += 1
        if r.clear and (local is None or local.clear):
            lo, best, other, check, motion = mid, trial, second, r, local
        else:
            hi = mid
        if hi - lo <= 2.0 ** -min(steps, 1075):
            break
    return CollisionLimit(best, check, lo, hi, trials, total, other, stopped, motion)
