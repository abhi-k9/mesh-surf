"""Preview a change in one chart of a connected rational cage."""

from dataclasses import dataclass, field
from math import isfinite

from ._chart import ChartEdit
from ._lr import Line, RefinementError


@dataclass(frozen=True, eq=False)
class ChartEditPlan:
    """A proposed knot edit. No control IDs are allocated until application."""

    chart: int
    requested: Line | None
    actual: Line | None
    created: tuple[int, ...]
    retired: tuple[int, ...]
    deviation_bound: float
    _owner: object = field(repr=False)
    _revision: object = field(repr=False)
    _state: tuple = field(repr=False)
    _required: float = field(default=0.0, repr=False)

    @property
    def stale(self):
        return self._owner._revision is not self._revision

    def apply(self, *, tolerance=0.0):
        """Commit to the original unmodified cage and return its ID changes."""
        if self.stale:
            raise ValueError("stale chart edit plan")
        tolerance = float(tolerance)
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("expected a finite nonnegative tolerance")
        if tolerance < self._required:
            raise RefinementError(
                f"deviation bound {self.deviation_bound:.8g} exceeds tolerance {tolerance:g}"
            )
        if self._state:
            self._owner._apply_chart(*self._state)
            object.__setattr__(self, "_state", ())
        return ChartEdit(self.created, self.retired)
