"""Numerical enclosures for the whole straight path of a fixed-weight edit."""

from dataclasses import dataclass
from itertools import islice
from sys import maxsize
from weakref import ref

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _fields, native_cells, overlaps
from ._fan import CORNERS
from ._lr import Cell
from ._mesh_bounds import _contains, _subnet, pole_subnet
from ._motion import (
    _area_path,
    _fold,
    _limit,
    bind_check,
    displacement,
    motion_limits,
    peak_growth,
    peak_turn,
)
from ._motion_coefficients import CoefficientCache
from ._motion_interval import _condition, swept
from ._motion_report import MotionCheck, MotionIssue, MotionWitness
from ._pole import corner_polynomial, iter_profile_cells, polynomial
from ._pole_normals import relative_bound
from ._spatial import count, selection
from ._strain_bounds import stretches
from ._support import WindowIndex


def _tangents(cells, lo, hi):
    lower = np.full((2, len(lo), 3), np.inf)
    upper = -lower
    for rows, _, _, fields in overlaps(cells, lo, hi, weighted=True):
        for j, values in enumerate(fields[1:3]):
            np.minimum.at(lower[j], rows, values.lo)
            np.maximum.at(upper[j], rows, values.hi)
    missing = lower > upper
    lower[missing] = np.nan
    upper[missing] = np.nan
    return tuple(Bounds(a, b) for a, b in zip(lower, upper))


def _panel_tangents(groups, indices, rect):
    """Evaluate one containing cell per row, preserving the inward side."""
    lo = np.empty((2, len(indices), 3))
    hi = np.empty_like(lo)
    start = 0
    first, last = indices.min(), indices.max()
    for roots, nets, source in groups:
        stop = start + len(roots)
        if stop <= first:
            start = stop
            continue
        rows = np.flatnonzero((indices >= start) & (indices < stop))
        if len(rows):
            ids = indices[rows] - start
            parent = roots[ids]
            boxes = rect[rows]
            if np.any(parent[:, ::2] > boxes[:, ::2]) or np.any(parent[:, 1::2] < boxes[:, 1::2]):
                raise ValueError("inconsistent panel motion layout")
            fields = _fields(parent, nets, source, boxes, ids, weighted=True)
            for k, values in enumerate(fields[1:3]):
                lo[k, rows], hi[k, rows] = values.lo, values.hi
        start = stop
        if start > last:
            break
    if first < 0 or last >= start:
        raise ValueError("missing panel motion cell")
    return tuple(Bounds(a, b) for a, b in zip(lo, hi, strict=True))


def _enclose(fields, chart, boxes, target, growth_target=np.inf, indices=None, length=False):
    results = []
    for start in range(0, len(boxes), 256):
        rect = boxes[start : start + 256]

        def tangents(groups, start=start, rect=rect):
            if indices is None:
                return _tangents(groups, rect[:, ::2], rect[:, 1::2])
            return _panel_tangents(groups, indices[start : start + len(rect)], rect)

        rows = [t for data in fields for t in tangents(data[chart])]
        rows = _condition(*rows)
        area = swept(
            *rows, target=target, growth_target=growth_target, expansion=True, conditioned=True
        )
        bounds = (
            stretches(*rows, conditioned=True)
            if length
            else (np.zeros(len(rect)), np.full(len(rect), np.inf))
        )
        results.append((*area, *bounds))
    return np.concatenate(results, axis=1)


def _motion_spans(fields, chart, box):
    """Cover one affected quadrant with common single-profile spans."""
    k = CORNERS.index((int(box.u0 >= 0.5), int(box.v0 >= 0.5)))
    base, change = (data[chart][k] for data in fields)
    contexts = base[2].details, change[2].details
    if not any(contexts):
        yield box
        return
    for a, b, c, d in base[0]:
        inner = Cell(max(a, box.u0), min(b, box.u1), max(c, box.v0), min(d, box.v1))
        if inner.u0 < inner.u1 and inner.v0 < inner.v1:
            yield from iter_profile_cells(inner, *contexts)


def _seed_profiles(fields, chart, boxes, room):
    """Replace a whole window only when all of its children fit."""
    seeded = []
    skipped = 0
    for box in boxes:
        spans = list(islice(_motion_spans(fields, chart, box), min(maxsize, room + 2)))
        if len(spans) > room + 1:
            seeded.append(box)
            skipped += 1
        elif spans:
            seeded.extend(spans)
            room -= len(spans) - 1
        else:
            seeded.append(box)
    return seeded, skipped


def _cubic_box(group, box):
    cells, nets, context = group
    for i, cell in enumerate(cells):
        root = Cell(*cell)
        if _contains(root, box):
            local = pole_subnet(nets[0, 0][i], root, box)
            return polynomial(local, box, context.details)
    return None


@dataclass
class _CoefficientBudget:
    limit: int | None
    used: int = 0
    skipped: int = 0

    def take(self):
        if self.used == self.limit:
            self.skipped += 1
            return False
        self.used += 1
        return True


@dataclass
class _Estimates:
    """Current per-box intersections of independent numerical bounds."""

    area: np.ndarray
    angle: np.ndarray
    growth: np.ndarray
    budget: _CoefficientBudget
    lengths: tuple | None = None
    requests: np.ndarray | None = None
    cache: CoefficientCache | None = None
    chart: int = -1

    def _key(self, i, box):
        # The chart and closed rectangle uniquely determine the corner,
        # after excluding disallowed pole sites.
        return self.chart, box, self.requests is not None and bool(self.requests[i])

    def reuse(self, i, box):
        if self.cache is None:
            return False
        key = self._key(i, box)
        found, result = self.cache.find(key)
        if found:
            self._intersect(i, result, key[-1])
        return found

    def unavailable(self, i, box):
        if self.cache is not None:
            self.cache.record(self._key(i, box), None)

    def tighten(self, i, h, d, pole, box):
        compute = self.requests is not None and self.requests[i]
        result = relative_bound(h, d, pole, expansion=True, stretch=compute, aspect=compute)
        if self.cache is not None:
            self.cache.record(self._key(i, box), result)
        self._intersect(i, result, compute)

    def _intersect(self, i, result, compute):
        if result is not None:
            self.area[i] = max(self.area[i], result[0])
            self.angle[i] = min(self.angle[i], result[1])
            self.growth[i] = min(self.growth[i], result[2])
            if compute:
                small, large, ratio = self.lengths
                ratio[i] = min(ratio[i], result[5])
                small[i] = max(small[i], result[3])
                large[i] = min(large[i], result[4])


def _outside(small, large, floor, ceiling, aspect, ratio):
    """Length constraints requiring further work."""
    result = (small < floor) | (large > ceiling)
    if np.isfinite(aspect):
        result |= (ratio > aspect) & (np.where(small > 0, large / small, np.inf) > aspect)
    return result


def _cubic_bounds(surface, delta, fields, chart, rect, estimates, failed, allow_poles):
    for k, (u, v) in enumerate(CORNERS):
        hits = failed & ((rect[:, 0] >= 0.5) == bool(u)) & ((rect[:, 2] >= 0.5) == bool(v))
        if (chart, k) in surface._singular and not allow_poles:
            # A sector can contain the pole while this particular
            # support band stays strictly away from the singular site.
            hits &= (rect[:, u] != u) | (rect[:, 2 + v] != v)
        for i in np.flatnonzero(hits):
            if not estimates.budget.take():
                continue
            box = Cell(*rect[i])
            if estimates.reuse(i, box):
                continue
            parts = []
            for q, f in zip((surface, delta), fields, strict=True):
                group = f[chart][k]
                local = None
                if (chart, k) in surface._singular and any(g[chart][k][2].details for g in fields):
                    local = corner_polynomial(
                        q._net((chart, k))[0, 0], box, (u, v), group[2].details
                    )
                parts.append(_cubic_box(group, box) if local is None else local)
            if any(p is None for p in parts):
                estimates.unavailable(i, box)
                continue
            pole = (
                (u, v)
                if (chart, k) in surface._singular and box[u] == u and box[2 + v] == v
                else None
            )
            estimates.tighten(i, *parts, pole, box)


def _panel_pairs(fields):
    """Match the source and displacement in native order."""
    pairs = []
    for original, delta in zip(*(data[-1] for data in fields), strict=True):
        if not np.array_equal(original[0], delta[0]):
            raise ValueError("inconsistent panel motion layout")
        pairs.extend(zip(original[0], original[1][0, 0], delta[1][0, 0], strict=True))
    return pairs


def _panel_bounds(fields, pairs, indices, rect, estimates, failed):
    for i in np.flatnonzero(failed):
        if not estimates.budget.take():
            continue
        child = Cell(*rect[i])
        if estimates.reuse(i, child):
            continue
        if pairs is None:
            pairs = _panel_pairs(fields)
        root, base, delta = pairs[indices[i]]
        parent = Cell(*root)
        if not _contains(parent, child):
            raise ValueError("inconsistent panel motion rectangle")
        if parent != child:
            base, delta = (_subnet(x, parent, child) for x in (base, delta))
        estimates.tighten(i, base, delta, None, child)
    return pairs


@dataclass
class _ProbeBudget:
    limit: int
    used: int = 0


def _probe(
    move,
    issues,
    area,
    angle,
    limit,
    allow_poles,
    cap=np.inf,
    floor=0.0,
    ceiling=np.inf,
    aspect=np.inf,
):
    budget = limit if isinstance(limit, _ProbeBudget) else _ProbeBudget(limit)
    for issue in issues:
        prefix = () if issue.chart is None else (issue.chart,)
        a, b, c, d = issue.bounds
        samples = [
            (0.5 * a + 0.5 * b, 0.5 * c + 0.5 * d, "++"),
            (a, c, "++"),
            (a, d, "+-"),
            (b, c, "-+"),
            (b, d, "--"),
        ]
        poles = set()
        if allow_poles and issue.chart is not None:
            poles = {c for k, c in enumerate(CORNERS) if (issue.chart, k) in move._owner._singular}
            samples.sort(key=lambda p: p[:2] not in poles)
        for u, v, side in samples:
            if budget.used >= budget.limit:
                return None
            budget.used += 1
            args = (*prefix, u, v)
            try:
                with np.errstate(all="ignore"):
                    path = _area_path(move, args, side, allow_poles)
                    fold = _fold(*path)
            except ValueError:
                continue
            if fold.ratio <= area:
                return MotionWitness(
                    issue.chart,
                    (u, v),
                    side,
                    float(fold.fraction),
                    "area",
                    float(fold.ratio),
                    (u, v) in poles,
                )
            if issue.area_upper > cap:
                try:
                    with np.errstate(all="ignore"):
                        value, t = peak_growth(*path)
                    if np.isfinite(value) and value > cap:
                        return MotionWitness(
                            issue.chart, (u, v), side, t, "growth", value, (u, v) in poles
                        )
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if (
                issue.stretch_lower < floor
                or issue.stretch_upper > ceiling
                or issue.anisotropy_upper > aspect
            ):
                # Endpoint extension is maximal by convexity. Interior
                # compression samples are witnesses only.
                for t in (1.0, 0.5, 0.25, 0.75):
                    try:
                        r = move.deformation(*args, fraction=t, side=side, allow_poles=allow_poles)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    if r.min_stretch < floor or r.max_stretch > ceiling:
                        reason, value = (
                            ("compression", r.min_stretch)
                            if r.min_stretch < floor
                            else ("stretch", r.max_stretch)
                        )
                        return MotionWitness(
                            issue.chart, (u, v), side, t, reason, float(value), (u, v) in poles
                        )
                    if r.anisotropy > aspect:
                        return MotionWitness(
                            issue.chart,
                            (u, v),
                            side,
                            t,
                            "anisotropy",
                            float(r.anisotropy),
                            (u, v) in poles,
                        )
                    if issue.stretch_lower >= floor and issue.anisotropy_upper <= aspect:
                        break
            if issue.angle_upper <= angle:
                continue
            try:
                with np.errstate(all="ignore"):
                    turn, t = peak_turn(*path)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if turn > angle:
                return MotionWitness(issue.chart, (u, v), side, t, "angle", turn, (u, v) in poles)
    return None


class MotionIndex:
    """Lazy starting derivative nets for repeated checks on one revision.

    Only the most recent partition and trial field are retained. Every
    call recomputes intervals and checks the requested limits. Up to
    coefficient_capacity scalar bound records are reused on that trial.
    """

    def __init__(self, surface, *, coefficient_capacity=256):
        self._coefficients = CoefficientCache(count(coefficient_capacity, "coefficient_capacity"))
        selection(surface, None)
        self._surface = surface
        self._revision = surface._revision
        self._source = {}
        self._trial = None

    @property
    def stale(self):
        return self._surface._revision is not self._revision

    def clear(self):
        """Release the cached partition without changing the surface."""
        self._source.clear()
        self._trial = None
        self._coefficients.clear()

    @property
    def coefficient_count(self):
        """Number of stored box bounds for the current trial."""
        return len(self._coefficients.results)

    @property
    def coefficient_hits(self):
        """Cumulative successful lookups since this trial was extracted."""
        return self._coefficients.hits

    @property
    def cell_count(self):
        """Number of cached starting rectangles, zero before extraction."""
        return sum(
            len(roots)
            for data in self._source.values()
            for groups in data.values()
            for roots, _, _ in groups
        )

    def _for(self, move):
        if self.stale or self._surface is not move._owner:
            raise ValueError("motion index must match the current surface")
        return self._source


def check_motion(
    move,
    source,
    /,
    max_angle=np.pi / 2,
    min_area_ratio=0.0,
    max_depth=0,
    max_boxes=4096,
    max_probes=0,
    allow_poles=False,
    split_profiles=False,
    *,
    tighten=False,
    motion_index=None,
    keep_regions=False,
    min_depth=0,
    max_area_ratio=None,
    min_stretch=None,
    max_stretch=None,
    max_anisotropy=None,
    max_coefficient_boxes=None,
    _remaining=None,
):
    if not isinstance(keep_regions, (bool, np.bool_)):
        raise TypeError("keep_regions must be boolean")
    regions = [] if keep_regions else None
    domain = getattr(move._owner, "domain", None)
    chart_count = len(move._owner._topology.faces) if domain is None else 0
    if motion_index is not None:
        if not isinstance(motion_index, MotionIndex):
            raise TypeError("expected a MotionIndex")
        source = motion_index._for(move)
    if not isinstance(tighten, (bool, np.bool_)):
        raise TypeError("tighten must be boolean")
    if not isinstance(split_profiles, (bool, np.bool_)):
        raise TypeError("split_profiles must be boolean")
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    coefficients = _CoefficientBudget(
        None
        if max_coefficient_boxes is None
        else count(max_coefficient_boxes, "max_coefficient_boxes")
    )
    probes = count(max_probes, "max_probes")
    depth = count(max_depth, "max_depth")
    minimum = count(min_depth, "min_depth")
    if minimum > depth:
        raise ValueError("min_depth exceeds max_depth")
    budget = count(max_boxes, "max_boxes")
    if budget == 0:
        raise ValueError("max_boxes must be positive")
    if _remaining is not None:
        budget = min(budget, _remaining)
    angle, area, cap = motion_limits(max_angle, min_area_ratio, max_area_ratio)
    length = min_stretch is not None or max_stretch is not None or max_anisotropy is not None
    aspect = (
        np.inf
        if max_anisotropy is None
        else _limit(max_anisotropy, "max_anisotropy", np.inf, False)
    )
    if aspect < 1:
        raise ValueError("max_anisotropy must be at least one")
    floor = 0.0 if min_stretch is None else _limit(min_stretch, "min_stretch", 1)
    ceiling = np.inf if max_stretch is None else _limit(max_stretch, "max_stretch", np.inf, False)
    if ceiling < 1:
        raise ValueError("max_stretch must include the initial tangent lengths")
    windows = move.affected_windows()
    if not windows:
        return bind_check(
            move,
            MotionCheck(
                1.0,
                0.0,
                0,
                angle,
                area,
                allow_poles=allow_poles,
                split_profiles=split_profiles,
                tighten=tighten,
                _domain=domain,
                _chart_count=chart_count,
                max_area_ratio=cap,
                min_stretch=floor,
                max_stretch=ceiling,
                max_anisotropy=aspect,
                area_upper=1.0,
                stretch_lower=1.0,
                stretch_upper=1.0,
                anisotropy_upper=1.0,
                regions=() if keep_regions else None,
            ),
        )
    if len(windows) > budget:
        issues = tuple(
            MotionIssue(w.chart, w.bounds, -np.inf, np.inf, examined=False) for w in windows
        )
        return bind_check(
            move,
            MotionCheck(
                -np.inf,
                np.inf,
                0,
                angle,
                area,
                issues,
                True,
                allow_poles=allow_poles,
                split_profiles=split_profiles,
                tighten=tighten,
                _domain=domain,
                _chart_count=chart_count,
                max_area_ratio=cap,
                min_stretch=floor,
                max_stretch=ceiling,
                max_anisotropy=aspect,
                regions=issues if keep_regions else None,
            ),
        )
    groups = {}
    for chart, box in windows:
        groups.setdefault(-1 if chart is None else chart, []).append(box)
    charts = None if -1 in groups else tuple(groups)
    ids = None
    if charts is None:
        ids = tuple(move._owner._layout.cell_ids[c] for c in groups[-1])
    support = WindowIndex(move._owner, windows) if charts is not None else None
    delta = displacement(move)
    # A compact handle can be dormant in just one of the two fields.
    # Use the same dyadic restriction order for both weight components.
    nested = support is not None and any(
        d.lr is None and len(d.handles) > 1
        for key in support.sectors
        for d in move._owner._in_cell.get(key, ())
    )
    overlay = delta if nested else None
    trial = motion_index._trial if motion_index is not None else None
    if trial is not None and trial[0]() is move:
        changes = trial[1]
    else:
        changes = native_cells(
            delta,
            charts,
            delta._origin,
            second_order=False,
            panel_ids=ids,
            overlay=move._owner if nested else None,
            support=support,
        )
        if motion_index is not None:
            motion_index._coefficients.clear()
            motion_index._trial = (ref(move), changes)
    # Cache just one source snapshot. A shorter trial can round a
    # displacement to zero and change the common subdivision.
    layout = (
        tuple(roots.tobytes() for chart in charts for roots, _, _ in changes[chart])
        if nested
        else None
    )
    key = charts, ids, windows, layout
    base = source.get(key)
    if base is None:
        base = native_cells(
            move._owner,
            charts,
            move._owner._origin,
            second_order=False,
            panel_ids=ids,
            overlay=overlay,
            support=support,
        )
        source.clear()
        source[key] = base
    fields = base, changes
    issues = []
    shortest, longest = 1.0, 1.0
    distortion = 1.0 if length else np.inf
    lower, upper, growth = 1.0, 0.0, 1.0
    target = 0.0 if tighten else angle
    growth_target = 1.0 if tighten else cap
    checked = len(windows)
    profile_added = profile_skipped = 0
    limited = False
    with np.errstate(all="ignore"):
        for chart, boxes in groups.items():
            if split_profiles and chart >= 0:
                seeds, skipped = _seed_profiles(fields, chart, boxes, budget - checked)
                checked += len(seeds) - len(boxes)
                profile_added += len(seeds) - len(boxes)
                profile_skipped += skipped
                limited |= bool(skipped)
                boxes = seeds
            rect = np.asarray(boxes)
            pairs = None
            indices = np.arange(len(rect)) if chart < 0 else None
            a, b, g, small, large = _enclose(
                fields, chart, rect, target, growth_target, indices, length
            )
            ratio = np.full(len(rect), np.inf)
            for level in range(depth + 1):
                failed = (a <= area) | (b > angle) | (g > cap)
                # A loose design limit can otherwise suppress useful
                # coefficient bounds on already accepted spans.
                retry = np.ones_like(failed) if tighten else failed
                requests = None
                if length:
                    small = np.maximum(small, np.maximum(0.0, a) / large)
                    requests = (
                        retry if tighten else _outside(small, large, floor, ceiling, aspect, ratio)
                    )
                    retry = retry | requests
                if retry.any():
                    estimates = _Estimates(
                        a,
                        b,
                        g,
                        coefficients,
                        (small, large, ratio) if length else None,
                        requests,
                        motion_index._coefficients if motion_index is not None else None,
                        chart,
                    )
                    if chart >= 0:
                        _cubic_bounds(
                            move._owner, delta, fields, chart, rect, estimates, retry, allow_poles
                        )
                    elif max(move._owner.degree) <= 5:
                        if coefficients.used == coefficients.limit:
                            coefficients.skipped += int(retry.sum())
                        else:
                            pairs = _panel_bounds(fields, pairs, indices, rect, estimates, retry)
                    failed = (a <= area) | (b > angle) | (g > cap)
                if length:
                    # sigma_min times sigma_max equals unsigned area.
                    small = np.maximum(small, np.maximum(0.0, a) / large)
                    # Compare on each leaf. Taking global extrema could pair
                    # the compression of one cell with expansion elsewhere.
                    ratio = np.minimum(ratio, np.where(small > 0, large / small, np.inf))
                    # At the same point, s_max² = area * anisotropy.
                    large = np.minimum(large, np.sqrt(g) * np.sqrt(ratio))
                    small = np.maximum(small, np.sqrt(np.maximum(a, 0.0)) / np.sqrt(ratio))
                    failed |= (small < floor) | (large > ceiling) | (ratio > aspect)
                lo, hi = rect[:, ::2], rect[:, 1::2]
                mid = lo * 0.5 + hi * 0.5
                split = (
                    (failed | (level < minimum))
                    & (level < depth)
                    & ((lo < mid) & (mid < hi)).all(axis=1)
                )
                take = np.flatnonzero(split)
                room = (budget - checked) // 4
                if level < minimum and len(take) > room:
                    take = take[np.argsort(~failed[take], kind="stable")]
                if len(take) > room:
                    limited = True
                    split[take[room:]] = False
                    take = take[:room]
                done = np.logical_not(split)
                if length:
                    distortion = max(distortion, float(ratio[done].max(initial=1.0)))
                shortest = min(shortest, float(small[done].min(initial=1.0)))
                longest = max(longest, float(large[done].max(initial=1.0)))
                growth = max(growth, float(g[done].max(initial=1.0)))
                lower = min(lower, float(a[done].min(initial=1.0)))
                upper = max(upper, float(b[done].max(initial=0.0)))
                for j in np.flatnonzero(done if keep_regions else (failed & done)):
                    leaf = MotionIssue(
                        None if chart == -1 else chart,
                        Cell(*map(float, rect[j])),
                        float(a[j]),
                        float(b[j]),
                        float(g[j]),
                        float(small[j]),
                        float(large[j]),
                        _ratio=float(ratio[j]),
                    )
                    if failed[j]:
                        issues.append(leaf)
                    if keep_regions:
                        regions.append(leaf)
                if not len(take):
                    break
                pattern = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], bool)
                starts = np.where(pattern, mid[take, None], lo[take, None])
                ends = np.where(pattern, hi[take, None], mid[take, None])
                rect = np.stack([starts, ends], axis=3).reshape(-1, 4)
                if indices is not None:
                    indices = indices[take].repeat(4)
                checked += len(rect)
                x, y, z, s, t = _enclose(
                    fields, chart, rect, target, growth_target, indices, length
                )
                ratio = ratio[take].repeat(4)
                small = np.maximum(s, small[take].repeat(4))
                large = np.minimum(t, large[take].repeat(4))
                g = np.minimum(z, g[take].repeat(4))
                a = np.maximum(x, a[take].repeat(4))
                b = np.minimum(y, b[take].repeat(4))
    probe_budget = _ProbeBudget(probes)
    witness = _probe(
        move, issues, area, angle, probe_budget, allow_poles, cap, floor, ceiling, aspect
    )
    return bind_check(
        move,
        MotionCheck(
            lower,
            upper,
            checked,
            angle,
            area,
            tuple(issues),
            limited,
            witness,
            allow_poles,
            split_profiles,
            profile_added,
            profile_skipped,
            tighten,
            tuple(regions) if keep_regions else None,
            coefficient_boxes=coefficients.used,
            coefficient_boxes_skipped=coefficients.skipped,
            probes_checked=probe_budget.used,
            area_upper=growth,
            stretch_lower=shortest,
            stretch_upper=longest,
            anisotropy_upper=distortion,
            _domain=domain,
            _chart_count=chart_count,
            max_area_ratio=cap,
            min_stretch=floor,
            max_stretch=ceiling,
            max_anisotropy=aspect,
        ),
    )


@dataclass(frozen=True)
class LimitedMove:
    """A checked drag prefix and the closest longer trial left unconfirmed."""

    move: object
    check: MotionCheck
    fraction: float
    rejected_fraction: float | None
    trials: int
    boxes_checked: int
    budget_exhausted: bool = False
    coefficient_boxes: int = 0

    def apply(self, **limits):
        """Commit just the confirmed prefix."""
        return self.move.apply(guard=self.check, **limits)


class MotionBudget:
    """Per-search work allowance and one geometry snapshot per moving cage."""

    def __init__(self, total, total_coefficient_boxes=None):
        self.coefficient_limit = (
            None
            if total_coefficient_boxes is None
            else count(total_coefficient_boxes, "total_coefficient_boxes")
        )
        self.limit = None if total is None else count(total, "total_boxes")
        if self.limit == 0:
            raise ValueError("total_boxes must be positive")
        self.checked = 0
        self.coefficients = 0
        self.blocked = False
        self.sources = {}

    @property
    def exhausted(self):
        return self.blocked or self.checked == self.limit

    def check(self, move, limits):
        if limits is None:
            return None
        source = self.sources.setdefault(id(move._owner), {})
        room = None if self.limit is None else self.limit - self.checked
        if self.coefficient_limit is not None:
            remaining = self.coefficient_limit - self.coefficients
            cap = limits.get("max_coefficient_boxes")
            if cap is not None:
                remaining = min(remaining, count(cap, "max_coefficient_boxes"))
            limits = {**limits, "max_coefficient_boxes": remaining}
        report = check_motion(move, source, _remaining=room, **limits)
        self.checked += report.boxes_checked
        self.coefficients += report.coefficient_boxes
        if (
            room is not None
            and room < count(limits.get("max_boxes", 4096), "max_boxes")
            and report.budget_exhausted
            and not report.clear
        ):
            self.blocked = True
        return report


def limit_motion(
    move, steps, total_boxes=None, initial_fraction=None, total_coefficient_boxes=None, **options
):
    steps = count(steps, "steps")
    hint = 0.5 if initial_fraction is None else _limit(initial_fraction, "initial_fraction", 1.0)
    budget = MotionBudget(total_boxes, total_coefficient_boxes)
    full = budget.check(move, options)
    if full.clear:
        return LimitedMove(
            move, full, 1.0, None, 1, budget.checked, coefficient_boxes=budget.coefficients
        )
    left, right = 0.0, 1.0
    best = move.scaled(0.0)
    guard = budget.check(best, options)
    trials = 1
    limited = False
    for _ in range(steps):
        if budget.exhausted:
            limited = True
            break
        mid = hint if trials == 1 and 0 < hint < 1 else 0.5 * (left + right)
        if not left < mid < right:
            break
        trial = move.scaled(mid)
        report = budget.check(trial, options)
        trials += 1
        if report.clear:
            best, guard, left = trial, report, mid
        else:
            right = mid
    return LimitedMove(
        best,
        guard,
        left,
        right,
        trials,
        budget.checked,
        limited or budget.blocked,
        budget.coefficients,
    )
