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
    partner: object = None
    budget_exhausted: bool = False

    def apply(self, **limits):
        """Commit only if the selected move has a clear, current check."""
        if self.partner is not None:
            return self.move.apply_pair(self.partner, check=self.check, **limits)
        return self.move.apply(collision_guard=self.check, **limits)


def limit_collisions(move, steps, partner=None, total_pairs=None, **options):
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
            return first, second, first.check_pair(second, **options)
        return first, None, first.check_collisions(**options)

    _, _, full = test(1.0)
    total = full.pairs_checked
    if full.clear:
        return CollisionLimit(move, full, 1.0, None, 1, total, partner)
    best, other, check = test(0.0)
    total += check.pairs_checked
    exhausted = total_pairs is not None and total == total_pairs
    if not check.clear:
        return CollisionLimit(best, check, 0.0, 0.0, 2, total, other, exhausted and check.truncated)
    lo, hi = 0.0, 1.0
    trials = 2
    stopped = False
    for _ in range(steps):
        if total_pairs is not None and total == total_pairs:
            stopped = True
            break
        mid = (lo + hi) * 0.5
        if not lo < mid < hi:
            break
        trial, second, r = test(mid)
        total += r.pairs_checked
        trials += 1
        if r.clear:
            lo, best, other, check = mid, trial, second, r
        else:
            hi = mid
    return CollisionLimit(best, check, lo, hi, trials, total, other, stopped)
