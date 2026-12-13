"""Launch and reconnect regular arcs at isolated quadratic branch points."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._continuation import _ANGLE, Sample, correct, length
from ._singular import _same_lines
from ._spatial import _EPS
from ._trace import TraceIssue, _check, _sample
from ._trace_domain import Domain


def matching_site(a, b, tol, *, across_creases=False, polished=False):
    """Represent a in b's chart pair if both native sites agree, allowing self swaps."""
    margin = 64 * _EPS * np.maximum(b.domain.span, np.abs(b.x))
    if polished:
        # The position equation at a quadratic touch can lose half the
        # precision in UV. Only relax this for redundant singular seeds,
        # never when deciding whether two graph nodes are the same.
        margin += _ANGLE * b.domain.span
        tol += margin @ b.speeds
    if length(a.point - b.point) > tol:
        return None
    for charts, x in a.domain.representations(a.x, across_creases=across_creases):
        if charts == b.domain.charts and np.all(abs(x - b.x) <= margin):
            return x
    return None


def _copies(center, tol):
    """Keep the two descriptions of a smooth seam for incoming arcs."""
    yield center
    for charts, x in center.domain.representations(center.x):
        if charts == center.domain.charts and np.array_equal(x, center.x):
            continue
        other = Sample(Domain(center.domain.surfaces, charts), x)
        if other.distance <= tol and length(other.point - center.point) <= tol:
            yield other


@dataclass(frozen=True)
class Launch:
    """A regular section just outside a junction on one of its four rays."""

    node: int
    ray: int
    center: Sample
    start: Sample
    sign: int
    step: float

    @property
    def key(self):
        return self.node, self.ray


def _velocity(center, direction):
    """Pull a candidate tangent back through both regular parameter maps."""
    if np.any(center.speeds == 0):
        return None
    columns = (center.columns / center.speeds[:, None]).reshape(2, 2, 3)
    velocity = []
    for basis in columns:
        v, _, rank, _ = np.linalg.lstsq(basis.T, direction, rcond=None)
        if rank != 2 or length(v @ basis - direction) > 1e-8:
            return None
        velocity.extend(v)
    v = np.array(velocity)
    v[abs(v) < 64 * _EPS] = 0
    return v / center.speeds


def _launch(center, direction, velocity, radius, angle, limits):
    """Intersect a small transverse plane, then test the first chord in reverse."""
    domain = center.domain
    h = min(limits.step, radius, 0.0625 / max(abs(velocity) / domain.span))
    event = domain.crossing(center.x, h * velocity)
    if event:
        h *= 0.5 * event[0]
    tol = limits.precision(center)
    for _ in range(24):
        if h <= tol:
            break
        point = center.point + h * direction
        start = correct(domain, center.x + h * velocity, tol, plane=(direction, point))
        if start is not None:
            start = start.snapped(tol)
            if not isinstance(start.frame, str) and not domain.shared(start.x):
                alignment = direction @ start.frame.tangent
                sign = 1 if alignment > 0 else -1
                # A nearby branch may also intersect the prediction plane.
                # Require the chord and tangent to select this ray uniquely.
                if (
                    length(start.point - point) <= angle * h
                    and length(sign * start.frame.tangent - direction) <= angle
                    and not domain.on_crease(start.x)
                ):
                    step = _check(start, center, -sign, h, limits)
                    if step is not None:
                        return start, sign, step
        h *= 0.5
    return None


class Junctions:
    """Index incoming sections by chart pair, including swapped self sites."""

    def __init__(self, surfaces, report, limits, issues):
        self.centers = []
        self.points = []
        self.starts = {}
        self.targets = defaultdict(list)
        self.arrivals = {}
        ambiguous = set()
        for p in report.points:
            a = _sample(surfaces, p.contact, limits.tolerance)
            a = a.snapped(limits.precision(a))
            for i, b in enumerate(self.centers):
                if matching_site(a, b, limits.tolerance) is not None:
                    if not _same_lines(p, self.points[i]):
                        ambiguous.add(i)
                    break
            else:
                self.centers.append(a)
                self.points.append(p)

        for i, p in enumerate(self.points):
            center = self.centers[i]
            if i in ambiguous or p.kind == "tangent":
                issues.append(
                    TraceIssue(center.contact, "ambiguous" if i in ambiguous else "tangent")
                )
            elif p.kind == "branch":
                if center.domain.on_crease(center.x):
                    issues.append(TraceIssue(center.contact, "crease"))
                else:
                    self._prepare(i, p, limits, issues)

    def _prepare(self, i, point, limits, issues):
        copies = tuple(_copies(self.centers[i], limits.tolerance))
        # Limit only rays directed toward a nearby junction on these sheets.
        # Unrelated charts and close parallel arcs should not shorten the
        # first chord until the normal cross product is lost to roundoff.
        charts = {a.domain.charts for a in copies}
        neighbors = []
        for j, b in enumerate(self.centers):
            if i != j and b.domain.charts in charts:
                delta = b.point - copies[0].point
                neighbors.append((delta, length(delta)))
        u, v = np.asarray(point.directions)
        angle = min(0.25, 0.4 * min(length(u + v), length(u - v)))
        for ray, direction in enumerate((u, -u, v, -v)):
            radius = min(
                (0.25 * d for delta, d in neighbors if direction @ delta > 0.5 * d),
                default=np.inf,
            )
            attempted = False
            for a in copies:
                velocity = _velocity(a, direction)
                if velocity is None:
                    attempted = True
                    continue
                if a.domain.transition(a.x, velocity):
                    continue
                attempted = True
                if limits.steps == 0:
                    break
                result = _launch(a, direction, velocity, radius, angle, limits)
                if result:
                    launch = Launch(i, ray, a, *result)
                    self.starts.setdefault(launch.key, launch)
                    self.targets[a.domain.charts].append(launch)
                    self.arrivals[launch.start] = launch
            if attempted and (i, ray) not in self.starts:
                reason = "step_limit" if limits.steps == 0 else "unresolved"
                issues.append(TraceIssue(copies[0].contact, reason))

    def __call__(self, a, sign, h, limits):
        """Test an incoming chord against a previously corrected section."""
        candidates = []
        for launch in self.targets.get(a.domain.charts, ()):
            if sign == -launch.sign:
                d = length(launch.start.point - a.point)
                if d <= 1.5 * h:
                    candidates.append((d, launch.start))
        for _, b in sorted(candidates, key=lambda item: item[0]):
            if _check(a, b, sign, h, limits) is None:
                continue
            # Predict independently from the incoming arc into the target
            # plane. Close parallel arcs can be within the chord tolerance.
            tangent = b.frame.tangent
            dist = (b.point - a.point) @ tangent / (a.frame.tangent @ tangent)
            trial = correct(
                a.domain,
                a.x + dist * a.frame.velocity,
                limits.precision(b),
                plane=(tangent, b.point),
            )
            if trial is not None and np.all(abs(trial.x - b.x) * b.speeds <= 8 * limits.tolerance):
                return b
        return None
