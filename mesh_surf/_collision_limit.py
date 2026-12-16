"""Select a checked prefix of a fixed-weight edit."""

from dataclasses import dataclass

from ._collisions import CollisionCheck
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

    def apply(self, **limits):
        """Commit only if the selected move has a clear, current check."""
        return self.move.apply(collision_guard=self.check, **limits)


def limit_collisions(move, steps, **options):
    steps = count(steps, "steps")
    full = move.check_collisions(**options)
    total = full.pairs_checked
    if full.clear:
        return CollisionLimit(move, full, 1.0, None, 1, total)
    best = move.scaled(0.0)
    check = best.check_collisions(**options)
    total += check.pairs_checked
    if not check.clear:
        return CollisionLimit(best, check, 0.0, 0.0, 2, total)
    lo, hi = 0.0, 1.0
    trials = 2
    for _ in range(steps):
        mid = (lo + hi) * 0.5
        if not lo < mid < hi:
            break
        trial = move.scaled(mid)
        r = trial.check_collisions(**options)
        total += r.pairs_checked
        trials += 1
        if r.clear:
            lo, best, check = mid, trial, r
        else:
            hi = mid
    return CollisionLimit(best, check, lo, hi, trials, total)
