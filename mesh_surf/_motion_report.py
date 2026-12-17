"""Local motion bounds, measurements and the guard carried by an edit."""

from dataclasses import dataclass, field

import numpy as np

from ._lr import Cell
from ._spatial import count


@dataclass(frozen=True)
class MotionIssue:
    """Bounds on one terminal rectangle. Only unresolved ones appear in issues."""

    chart: int | None
    bounds: Cell
    area_lower: float
    angle_upper: float
    area_upper: float = np.inf
    stretch_lower: float = 0.0
    stretch_upper: float = np.inf

    examined: bool = field(default=True, kw_only=True)
    _ratio: float = field(default=np.inf, repr=False, kw_only=True)

    @property
    def anisotropy_upper(self):
        """Conservative local bound on the ratio of principal stretches."""
        return min(
            self._ratio,
            self.stretch_upper / self.stretch_lower if self.stretch_lower > 0 else np.inf,
        )


@dataclass(frozen=True)
class MotionWitness:
    """One measured violation at an inward-sided parameter and drag fraction."""

    chart: int | None
    uv: tuple[float, float]
    side: str
    fraction: float
    reason: str
    value: float
    at_pole: bool = False

    @property
    def site(self):
        """Positional arguments for a panel or mesh evaluation."""
        return self.uv if self.chart is None else (self.chart, *self.uv)


@dataclass(frozen=True)
class MotionCheck:
    """Numerical bounds on a proposed motion, including all intermediate states."""

    area_lower: float
    angle_upper: float
    boxes_checked: int
    max_angle: float
    min_area_ratio: float
    issues: tuple[MotionIssue, ...] = ()
    budget_exhausted: bool = False
    witness: MotionWitness | None = None
    allow_poles: bool = False
    split_profiles: bool = False
    profile_boxes_added: int = 0
    profile_windows_skipped: int = 0
    tighten: bool = False
    regions: tuple[MotionIssue, ...] | None = None
    _chart_count: int = field(default=0, repr=False)
    area_upper: float = np.inf
    stretch_lower: float = 0.0
    stretch_upper: float = np.inf
    max_area_ratio: float = np.inf
    min_stretch: float = 0.0
    max_stretch: float = np.inf
    anisotropy_upper: float = np.inf
    max_anisotropy: float = np.inf
    probes_checked: int = 0
    coefficient_boxes: int = 0
    coefficient_boxes_skipped: int = 0
    _domain: Cell | None = field(default=None, repr=False)
    _plan: object = field(init=False, default=None, repr=False, compare=False)

    def regions_at(self, *site):
        """Return incident closed leaves, including both sides of a knot."""
        if self.regions is None:
            raise ValueError("request keep_regions=True when checking motion")
        return self._at(self.regions, site)

    def issues_at(self, *site):
        """Unconfirmed leaves incident to a site, even with keep_regions disabled."""
        return self._at(self.issues, site)

    def _at(self, regions, site):
        if len(site) == 2 and not self._chart_count:
            chart = None
        elif len(site) == 3:
            chart = count(site[0], "chart")
            if chart >= self._chart_count:
                raise ValueError("invalid chart for this motion")
        else:
            raise ValueError("expected u, v and an optional leading chart")
        u, v = site[-2:]
        if any(np.ndim(x) or np.iscomplexobj(x) for x in (u, v)):
            raise ValueError("expected real scalar coordinates")
        u, v = float(u), float(v)
        a, b, c, d = self._domain or (0, 1, 0, 1)
        if not (a <= u <= b and c <= v <= d):
            raise ValueError("site outside motion domain")
        return tuple(
            r
            for r in regions
            if r.chart == chart
            and r.bounds.u0 <= u <= r.bounds.u1
            and r.bounds.v0 <= v <= r.bounds.v1
        )

    def covers(self, move):
        """True only for the same still-current preview."""
        return self._plan is not None and self._plan() is move and not move.stale

    def reasons(self, region=None):
        """Return limits that the given bounds fail to establish, in stable order.

        Omit region for the full check. A single leaf can fail several limits.
        """
        if (region is None and self.issues and not self.boxes_checked) or (
            region is not None and not region.examined
        ):
            return ("unexamined",)
        r = self if region is None else region
        return tuple(
            name
            for name, passes in (
                ("area", r.area_lower > self.min_area_ratio),
                ("angle", r.angle_upper <= self.max_angle),
                ("growth", r.area_upper <= self.max_area_ratio),
                ("compression", r.stretch_lower >= self.min_stretch),
                ("stretch", r.stretch_upper <= self.max_stretch),
                ("anisotropy", r.anisotropy_upper <= self.max_anisotropy),
            )
            if not passes
        )

    @property
    def clear(self):
        return not self.reasons()

    @property
    def status(self):
        """A witness demonstrates a violation. Inconclusive bounds alone do not."""
        if self.witness is not None:
            return "violation"
        return "clear" if self.clear else "unresolved"

    def issue_counts(self):
        """Number of inconclusive leaves for each limit, including unexamined windows."""
        counts = {}
        for issue in self.issues:
            for name in self.reasons(issue):
                counts[name] = counts.get(name, 0) + 1
        return counts

    @property
    def witness_region(self):
        """Select the probed leaf using both one-sided evaluation directions."""
        w = self.witness
        if w is not None:
            for leaf in self.issues_at(*w.site):
                a, b, c, d = leaf.bounds
                if w.uv[0] != (b if w.side[0] == "+" else a) and w.uv[1] != (
                    d if w.side[1] == "+" else c
                ):
                    return leaf
        return None
