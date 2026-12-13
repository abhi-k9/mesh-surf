"""Adaptive marching of regular surface intersections in model space."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._continuation import Sample, correct, length, polish
from ._intersect import Contact, IntersectionReport, intersections
from ._spatial import count, selection
from ._trace_domain import Domain


@dataclass(frozen=True)
class IntersectionCurve:
    """Ordered contact polylines, split wherever either chart changes."""

    spans: tuple[tuple[Contact, ...], ...]
    start_reason: str
    end_reason: str

    @property
    def closed(self):
        return self.end_reason == "closed"


@dataclass(frozen=True)
class TraceIssue:
    """Contact where tracing failed to start or complete an arc."""

    contact: Contact
    reason: str


@dataclass(frozen=True)
class TraceReport:
    """Traced components, untraced seeds and the optional initial search."""

    curves: tuple[IntersectionCurve, ...]
    issues: tuple[TraceIssue, ...]
    search: IntersectionReport | None


def _positive(value, name):
    if np.ndim(value) or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be a finite positive distance")
    return float(value)


@dataclass(frozen=True)
class _Limits:
    tolerance: float
    chord: float
    step: float
    steps: int

    def precision(self, sample):
        # Keep corrector noise well below the requested chord error. Allow
        # for roundoff at large world coordinates, never relax tolerance.
        rounding = 16 * np.finfo(float).eps * np.abs(sample.point).max()
        # A small angle amplifies normal residual into transverse error.
        sine = sample.frame.sine if not isinstance(sample.frame, str) else 1.0
        target = min(1e-4 * self.tolerance, 1e-3 * sine * self.chord)
        return min(self.tolerance, max(rounding, target))


class _Span:
    """Keep chords grouped by chart pair for reusing traced components."""

    def __init__(self, samples):
        self.domain = samples[0].domain
        self.params = np.array([s.x for s in samples])
        self.points = np.array([s.point for s in samples])
        self.chords = np.diff(self.points, axis=0)
        self.squared = np.sum(self.chords**2, axis=1)

    def covers(self, seed, x, limits):
        # Spatial proximity alone would merge distinct sheets. Correct the
        # interpolated UV pair in the seed plane and check both parameters.
        delta = seed.point - self.points[:-1]
        t = np.clip(np.sum(delta * self.chords, axis=1) / self.squared, 0, 1)
        distance = np.hypot.reduce(delta - t[:, None] * self.chords, axis=1)
        for i in np.flatnonzero(distance <= limits.chord + 2 * limits.tolerance):
            a, b = self.params[i : i + 2]
            trial = correct(
                self.domain,
                a + t[i] * (b - a),
                limits.precision(seed),
                plane=(seed.frame.tangent, seed.point),
            )
            if trial is not None and np.all(
                np.abs(trial.x - x) * trial.speeds <= 8 * limits.tolerance
            ):
                return True
        return False


def _predict(a, tangent, velocity, h, tol):
    """Correct the predictor, landing on a knot or edge before crossing it."""
    domain = a.domain
    delta = h * velocity
    hit = domain.crossing(a.x, delta)
    if hit:
        fraction, k, value = hit
        return correct(domain, a.x + fraction * delta, tol, fixed=(k, value))

    b = correct(domain, a.x + delta, tol, plane=(tangent, a.point + h * tangent))
    if b is not None:
        # Newton can reach an interior knot earlier than the predictor.
        hit = domain.crossing(a.x, b.x - a.x)
        if hit and hit[0] < 1:
            fraction, k, value = hit
            return correct(domain, a.x + fraction * (b.x - a.x), tol, fixed=(k, value))
    return b


def _check(a, b, sign, h, limits):
    """Reject backtracking, large turns, branch jumps and excessive sag."""
    d = b.point - a.point
    size = length(d)
    tol = limits.precision(a)
    if b.domain.shared(b.x) or size <= tol or size > min(1.5 * h, limits.step) + tol:
        return None
    direction = d / size
    tangent, velocity = a.frame.tangent, a.frame.velocity
    if sign * (direction @ tangent) < 0.9:
        return None
    # Bound the extent of the Newton correction in both parameter charts.
    if np.any(np.abs((b.x - a.x) * a.speeds) > 2 * size * (1 + np.abs(velocity * a.speeds))):
        return None
    event = a.domain.crossing(a.x, b.x - a.x)
    if event and event[0] < 1:
        return None
    if (
        not a.domain.on_crease(b.x)
        and not isinstance(b.frame, str)
        and sign * (direction @ b.frame.tangent) < 0.9
    ):
        return None
    target = a.point + 0.5 * d
    mid = correct(a.domain, 0.5 * (a.x + b.x), tol, plane=(direction, target))
    if mid is None or isinstance(mid.frame, str) or sign * (direction @ mid.frame.tangent) < 0.9:
        return None
    sag = length(mid.point - target)
    if sag > limits.chord:
        return None
    # Sag varies quadratically with step size on a smooth arc.
    return h * min(2.0, 0.9 * np.sqrt(limits.chord / max(sag, 0.01 * limits.chord)))


def _advance(a, sign, h, start, limits, targets=None):
    """Adaptive tangent prediction with a separate corrected midpoint test."""
    tangent, velocity = a.frame.tangent, a.frame.velocity
    tangent = sign * tangent
    velocity = sign * velocity
    h = min(h, limits.step, 0.125 / max(np.abs(velocity) / a.domain.span))
    tol = limits.precision(a)
    for _ in range(24):
        if h <= tol:
            break
        if targets is not None:
            # Give the graph a chance to finish at a regular point on an
            # incoming branch before predicting across the rank loss.
            goal = targets(a, sign, h, limits)
            if goal is not None:
                return goal, None
        # Reuse the original point at closure. Subject the closing chord
        # to exactly the same accuracy and direction tests as any other.
        if (
            start is not None
            and a.domain.charts == start.domain.charts
            and length(start.point - a.point) <= 1.5 * h + tol
        ):
            step = _check(a, start, sign, h, limits)
            if step is not None:
                return start, step
        b = _predict(a, tangent, velocity, h, tol)
        if b is not None:
            b = b.snapped(tol)
            step = _check(a, b, sign, h, limits)
            if step is not None:
                return b, step
        h *= 0.5
    return None


def _walk(seed, sign, limits, *, targets=None, step=None):
    """March one way. Each span stores both UV descriptions of its own ends."""
    a = seed
    spans = [[a]]
    if step is None:
        step = limits.step
    for i in range(limits.steps + 1):
        if a.domain.on_crease(a.x):
            return spans, "crease"
        if isinstance(a.frame, str):
            return spans, a.frame
        tangent, velocity = a.frame.tangent, a.frame.velocity
        event = a.domain.transition(a.x, sign * velocity)
        if isinstance(event, str):
            return spans, event
        if event:
            other = Sample(*event)
            if (
                other.distance > limits.tolerance
                or length(a.point - other.point) > limits.tolerance
            ):
                return spans, "unresolved"
            if isinstance(other.frame, str):
                return spans, other.frame
            if other.frame.tangent @ tangent < 0.99 or other.domain.transition(
                other.x, sign * other.frame.velocity
            ):
                return spans, "unresolved"
            a = other
            if i == 0:
                spans.clear()
            spans.append([a])

        start = spans[0][0] if i >= 3 else None
        if (
            start is not None
            and a.domain.charts == start.domain.charts
            and np.all(np.abs(a.x - start.x) * a.speeds <= limits.precision(a))
        ):
            spans[-1][-1] = start
            return spans, "closed"
        if i == limits.steps:
            return spans, "step_limit"
        next_step = _advance(a, sign, step, start, limits, targets)
        if next_step is None:
            return spans, "unresolved"
        a, step = next_step
        spans[-1].append(a)
        if step is None:
            return spans, "branch"
        if a is start:
            return spans, "closed"
    raise AssertionError("unreachable")


def _trace(seed, limits):
    forward, end = _walk(seed, 1, limits)
    if end == "closed":
        return forward, end, end
    backward, start = _walk(seed, -1, limits)
    if start == "closed":
        return backward, start, start
    spans = [span[::-1] for span in reversed(backward)]
    if spans[-1][-1] is forward[0][0]:
        spans[-1].extend(forward.pop(0)[1:])
    return spans + forward, start, end


def _sample(surfaces, contact, tol):
    if not isinstance(contact, Contact):
        raise TypeError("seeds must contain Contact instances")
    first, second = contact.first, contact.second
    domain = Domain(surfaces, (first.chart, second.chart))
    x = np.array((*first.uv, *second.uv), dtype=float)
    if x.shape != (4,) or not np.all((domain.lo <= x) & (x <= domain.hi)):
        raise ValueError("seed parameters outside chart domain")
    if domain.shared(x):
        raise ValueError("self-intersection seeds require two distinct sites")
    sample = Sample(domain, x)
    if sample.distance > tol:
        raise ValueError("seed sites no longer agree within tolerance")
    return sample


def _limits(tolerance, chord_tolerance, max_step, max_steps):
    return _Limits(
        _positive(tolerance, "tolerance"),
        _positive(chord_tolerance, "chord_tolerance"),
        np.inf if max_step is None else _positive(max_step, "max_step"),
        count(max_steps, "max_steps"),
    )


def _remember(spans, traced):
    for span in spans:
        if len(span) > 1:
            traced[span[0].domain.charts].append(_Span(span))


def trace_intersections(
    first,
    second=None,
    *,
    seeds=None,
    tolerance=1e-8,
    chord_tolerance=1e-4,
    max_step=None,
    max_steps=2048,
    max_depth=5,
    max_pairs=20000,
    isolate=False,
):
    """Trace regular crossings from contact witnesses in both directions.

    Omit second for self-intersections. By default run intersections with
    tolerance, max_depth and max_pairs. Alternatively supply an iterable of
    Contact seeds to skip discovery. Always check the search, issues and
    both endpoint reasons. To look for multiple components per pair use
    isolate=True without explicit seeds. Check search.unresolved even
    when curves were found. Discovery is numerical and can miss components.

    Distances are model units. tolerance limits the separation of paired
    sites. chord_tolerance controls sampled midpoint sag, not a certified
    error bound. max_step caps chord length. max_steps limits accepted
    steps in each direction from each seed.
    """
    surfaces = (first, first if second is None else second)
    for surface in surfaces:
        selection(surface, None)
    limits = _limits(tolerance, chord_tolerance, max_step, max_steps)
    search = None
    if seeds is not None and isolate:
        raise ValueError("isolate requests a search and cannot be used with explicit seeds")
    if seeds is None:
        search = intersections(
            *surfaces,
            tolerance=tolerance,
            max_depth=max_depth,
            max_pairs=max_pairs,
            isolate=isolate,
        )
        seeds = search.contacts
    issues = []
    curves = _regular(surfaces, seeds, limits, issues, defaultdict(list))
    return TraceReport(tuple(curves), tuple(issues), search)


def _regular(surfaces, seeds, limits, issues, traced, skip=None):
    """Trace seeds outside the spans already visited by either search."""
    for contact in seeds:
        sample = _sample(surfaces, contact, limits.tolerance)
        seed = polish(sample, limits.precision(sample))
        if seed is None or seed.domain.shared(seed.x):
            issues.append(TraceIssue(sample.contact, "unresolved"))
            continue
        if skip is not None and skip(seed):
            continue
        if isinstance(seed.frame, str):
            issues.append(TraceIssue(seed.contact, seed.frame))
            continue
        if any(
            span.covers(seed, x, limits)
            for key, x in seed.domain.representations(seed.x)
            for span in traced.get(key, ())
        ):
            continue
        spans, start, end = _trace(seed, limits)
        spans = [span for span in spans if len(span) > 1]
        if not spans:
            issues.append(TraceIssue(seed.contact, end))
            continue
        _remember(spans, traced)
        yield IntersectionCurve(tuple(tuple(p.contact for p in span) for span in spans), start, end)
