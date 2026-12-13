"""Joint adaptive integration of surface properties."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from . import _centroid, _inertia_bounds
from ._area import (
    AreaBounds,
    _area_summary,
    _area_width,
    _inertia_options,
    _integrate,
    _Partition,
    _prepare,
)
from ._mass import facet_mass_properties
from ._property_edits import changed_rows, needs_recut, recut, snapshot
from ._scalar import ScalarBounds, sheet_mass
from ._spatial import count
from ._trim import TrimmedSurface


@dataclass(frozen=True)
class FacetDiscrepancy:
    """Absolute mass, Euclidean center and Frobenius tensor errors."""

    mass: tuple[float, float]
    centroid: tuple[float, float]
    inertia: tuple[float, float]

    def check(self, *, mass_tolerance=None, centroid_tolerance=None, inertia_tolerance=None):
        """Classify physical error limits using both endpoints of each enclosure."""
        targets = _error_targets(mass_tolerance, centroid_tolerance, inertia_tolerance)
        return self._check(targets)

    def _check(self, targets):
        exceeded = []
        unresolved = []
        for name, threshold in targets.items():
            lower, upper = getattr(self, name)
            if lower > threshold:
                exceeded.append(name)
            elif upper > threshold:
                unresolved.append(name)
        return FacetCheck(self, tuple(exceeded), tuple(unresolved))


@dataclass(frozen=True)
class FacetCheck:
    """A pass needs every requested upper error bound within tolerance."""

    errors: FacetDiscrepancy
    exceeded: tuple[str, ...]
    unresolved: tuple[str, ...]
    reason: str | None = None

    @property
    def passed(self):
        return not self.exceeded and not self.unresolved

    @property
    def decided(self):
        return bool(self.exceeded) or not self.unresolved


def _error_targets(mass, centroid, inertia):
    options = {"mass": mass, "centroid": centroid, "inertia": inertia}
    targets = {k: _target(v, k) for k, v in options.items() if v is not None}
    if not targets:
        raise ValueError("provide at least one error tolerance")
    return targets


@dataclass(frozen=True, eq=False)
class SurfaceProperties:
    """Surface enclosures using a single adaptive partition and evaluation budget."""

    area: AreaBounds
    mass: ScalarBounds
    centroid: _centroid.CentroidBounds
    inertia: _inertia_bounds.InertiaBounds
    principal: _inertia_bounds.PrincipalBounds
    density: float
    about: tuple[float, float, float] | None
    unmet: tuple[str, ...]
    reason: str | None = None

    def compare_facets(self, mesh):
        """Compare a completed sheet in the same frame with the stored bounds."""
        p = facet_mass_properties(mesh, density=self.density)
        return self._discrepancy(p)

    def _discrepancy(self, p):
        tensor = p.inertia if self.about is None else p.inertia_about(self.about)
        return FacetDiscrepancy(
            self.mass.error_interval(p.mass),
            self.centroid.error_interval(p.centroid),
            self.inertia.error_interval(tensor),
        )

    @property
    def elements_checked(self):
        return self.area.elements_checked

    @property
    def converged(self):
        return self.reason is None and not self.unmet


def _target(value, name):
    if value is None:
        return None
    if (
        np.ndim(value)
        or np.iscomplexobj(value)
        or isinstance(value, (bool, np.bool_))
        or not 0 < float(value) < np.inf
    ):
        raise ValueError(f"{name}_tolerance must be positive and finite")
    return float(value)


class _Joint:
    def __init__(self, about, density, targets):
        self.about, self.density = _inertia_options(about, density)
        self.targets = {
            key: _target(value, key) for key, value in targets.items() if value is not None
        }
        self.active = tuple(self.targets)

    def summarize(self, origin, values, checked, previous):
        area = _area_summary(values[:, :2], checked, previous.area if previous else None)
        local = _centroid.local_mean(values[:, :8])
        center = _centroid.summarize(
            origin, values[:, :8], checked, previous.centroid if previous else None, local=local
        )
        # Density and reference only affect the tensor. Keep the tighter
        # area and centroid from earlier partitions after either change.
        about = None if self.about is None else tuple(map(float, self.about))
        same_tensor = previous is not None and (previous.density, previous.about) == (
            self.density,
            about,
        )
        inertia = _inertia_bounds.summarize(
            origin,
            self.about,
            self.density,
            values,
            checked,
            previous.inertia if same_tensor else None,
            local=local,
        )
        mass = sheet_mass(area, self.density)
        principal = inertia.principal()
        entries = {
            "principal": principal,
            "area": area,
            "mass": mass,
            "centroid": center,
            "inertia": inertia,
        }
        self.active = tuple(k for k, t in self.targets.items() if entries[k].width > t)
        self._rank(entries)
        return SurfaceProperties(
            area,
            mass,
            center,
            inertia,
            principal,
            self.density,
            about,
            self.active,
            center.reason or inertia.reason or mass.reason,
        )

    def _rank(self, entries):
        # Use a dimensionless ratio so model units cannot dominate a joint
        # decision. Normalize before weighting to handle extreme targets.
        ratios = {k: entries[k].width / self.targets[k] for k in self.active}
        worst = max(ratios.values(), default=1.0)
        self.weights = {
            k: r / worst if np.isfinite(worst) else float(np.isinf(r)) for k, r in ratios.items()
        }

    def priority(self, values):
        # Compare fractions of uncertainty, never raw widths in different units.
        finite = np.isfinite(values).all(axis=1)
        scores = np.where(finite, 0.0, np.inf)
        if not finite.any():
            return scores
        values = values[finite]
        for key in self.active:
            if key in ("area", "mass"):
                width = _area_width(values)
            elif key == "centroid":
                width = _centroid.priority(values[:, :8])
            else:
                width = _inertia_bounds.priority(values)
            largest = width.max()
            if largest > 0:
                relative = width / largest if np.isfinite(largest) else np.isinf(width)
                scores[finite] = np.maximum(scores[finite], relative * self.weights[key])
        return scores


class _FacetGoal(_Joint):
    def __init__(self, mesh, about, density, targets, *, allow_deferral=False):
        self.allow_deferral = allow_deferral
        self.deferred = False
        super().__init__(about, density, targets)
        # The facet geometry stays fixed throughout the adaptive search.
        self.candidate = facet_mass_properties(mesh, density=self.density)

    def summarize(self, *args):
        result = super().summarize(*args)
        self.check = result._discrepancy(self.candidate)._check(self.targets)
        # A narrow interval straddling the physical threshold can cost
        # much more to resolve than checking a finer candidate.
        self.deferred = (
            self.allow_deferral
            and not self.check.decided
            and all(
                hi - lo <= self.targets[key]
                for key in self.check.unresolved
                for lo, hi in (getattr(self.check.errors, key),)
            )
        )
        self.active = () if self.check.decided or self.deferred else self.check.unresolved
        self._rank({k: getattr(result, k) for k in self.active})
        return replace(result, unmet=self.active)


def surface_properties(
    surface,
    bounds=None,
    *,
    chart=None,
    about=None,
    density=1.0,
    area_tolerance=None,
    mass_tolerance=None,
    centroid_tolerance=None,
    inertia_tolerance=None,
    principal_tolerance=None,
    max_depth=8,
    max_elements=100000,
    subdivision="quarters",
):
    """Compute area, mass, centroid and inertia together with separate absolute width targets."""
    plan = SurfaceIntegration(surface, bounds, chart=chart, subdivision=subdivision)
    return plan.measure(
        about=about,
        density=density,
        area_tolerance=area_tolerance,
        mass_tolerance=mass_tolerance,
        centroid_tolerance=centroid_tolerance,
        inertia_tolerance=inertia_tolerance,
        principal_tolerance=principal_tolerance,
        max_depth=max_depth,
        max_elements=max_elements,
    )


@dataclass(frozen=True)
class IntegrationWork:
    """Evaluation counters at the end of a successful measure call."""

    elements_checked: int = 0
    new_evaluations: int = 0
    active_elements: int = 0
    deepest_level: int = 0


@dataclass(frozen=True, eq=False)
class IntegrationCells:
    """Active cells, with two opposite rectangle corners or three triangle corners."""

    charts: np.ndarray
    levels: np.ndarray
    uv_lower: np.ndarray
    uv_upper: np.ndarray
    area_bounds: np.ndarray


class SurfaceIntegration:
    """Reusable refinement on a fixed surface domain. Construction is lazy."""

    def __init__(self, surface, bounds=None, *, chart=None, subdivision="quarters"):
        self._surface = surface
        self._source = surface.surface if isinstance(surface, TrimmedSurface) else surface
        self._revision = getattr(self._source, "_revision", None)
        self._bounds = None if bounds is None else np.array(bounds, copy=True)
        self._chart = chart
        self._subdivision = subdivision
        self._state = None
        self._previous = None
        self._work = IntegrationWork()

    @property
    def work(self):
        """Work of the last call, including discarded trial cuts."""
        return self._work

    @property
    def stale(self):
        return self._revision is not getattr(self._source, "_revision", None) or (
            isinstance(self._surface, TrimmedSurface) and self._surface.stale
        )

    def cells(self):
        """Copy the current partition for visualization or local error analysis."""
        if self.stale:
            raise ValueError("stale integration, refresh before inspecting cells")
        state = self._state
        if state is None:
            raise ValueError("measure the surface before inspecting cells")
        if state.elements.ndim == 4:
            low, high = state.elements[:, :, 0], state.elements[:, :, 1]
        else:
            low = high = state.elements

        def snapshot_array(data):
            result = data.copy()
            result.setflags(write=False)
            return result

        return IntegrationCells(
            *(
                snapshot_array(x)
                for x in (state.labels, state.levels, low, high, state.values[:, :2])
            )
        )

    def refresh(self, *, max_elements=100000):
        """Re-evaluate leaves affected by control edits. Return the new evaluation count."""
        limit = count(max_elements, "max_elements")
        if isinstance(self._surface, TrimmedSurface):
            self._surface._check()
        if not self.stale:
            self._work = replace(self._work, new_evaluations=0)
            return 0
        source = self._source
        if self._state is None:
            self._revision = source._revision
            return 0
        state = self._state
        rows = changed_rows(source, self._saved, state)
        checked = state.checked + len(rows)
        if checked > limit:
            raise ValueError("max_elements is too small to refresh the changed leaves")
        if not len(rows):
            self._revision = source._revision
            self._saved = snapshot(source)
            self._work = replace(self._work, new_evaluations=0)
            return 0
        _, roots, labels, evaluate, _ = _prepare(
            source,
            self._bounds,
            self._chart,
            limit,
            self._subdivision,
            "centered",
            2,
            previous=self._evaluate,
            changed=state.labels[rows],
        )
        if needs_recut(source, self._saved):
            state, rows = recut(state, rows, roots, labels, limit - state.checked)
            checked = state.checked + len(rows)
        values = state.values.copy()
        if len(rows):
            with np.errstate(all="ignore"):
                values[rows] = evaluate(state.elements[rows], state.labels[rows])
        self._state = replace(state, values=values, checked=checked)
        self._evaluate = evaluate
        self._previous = None
        self._work = replace(
            self._work,
            elements_checked=checked,
            new_evaluations=len(rows),
            active_elements=len(state.labels),
        )
        self._saved = snapshot(source)
        self._revision = source._revision
        return len(rows)

    def measure(
        self,
        *,
        about=None,
        density=1.0,
        area_tolerance=None,
        mass_tolerance=None,
        centroid_tolerance=None,
        inertia_tolerance=None,
        principal_tolerance=None,
        max_depth=8,
        max_elements=100000,
    ):
        """Refine toward the requested tolerances under a cumulative evaluation cap."""
        if self.stale:
            raise ValueError("stale integration, rebuild after editing")
        targets = {
            "area": area_tolerance,
            "mass": mass_tolerance,
            "centroid": centroid_tolerance,
            "inertia": inertia_tolerance,
            "principal": principal_tolerance,
        }
        return self._solve(_Joint(about, density, targets), max_depth, max_elements)

    def check_facets(
        self,
        mesh,
        *,
        about=None,
        density=1.0,
        mass_tolerance=None,
        centroid_tolerance=None,
        inertia_tolerance=None,
        max_depth=8,
        max_elements=100000,
    ):
        """Refine until the completed mesh meets or exceeds a requested error limit."""
        if self.stale:
            raise ValueError("stale integration, rebuild after editing")
        targets = _error_targets(mass_tolerance, centroid_tolerance, inertia_tolerance)
        return self._compare(mesh, about, density, targets, max_depth, max_elements)

    def _compare(
        self, mesh, about, density, targets, max_depth, max_elements, *, allow_deferral=False
    ):
        goal = _FacetGoal(mesh, about, density, targets, allow_deferral=allow_deferral)
        result = self._solve(goal, max_depth, max_elements)
        if goal.deferred:
            return replace(goal.check, reason="deferred")
        if (
            allow_deferral
            and not goal.check.decided
            and result.reason in ("element_limit", "depth_limit")
        ):
            # Even when integration cannot advance, a different mesh may fit.
            # The best possible candidate is the center of the reference box.
            def attainable(name):
                bounds = getattr(result, name)
                width = np.asarray(bounds.upper - bounds.lower)
                return np.hypot.reduce(width.ravel() * 0.5) <= targets[name]

            with np.errstate(all="ignore"):
                if all(attainable(k) for k in targets):
                    return replace(goal.check, reason="deferred")
        return replace(goal.check, reason=None if goal.check.decided else result.reason)

    def _solve(self, joint, max_depth, max_elements):
        depth = count(max_depth, "max_depth")
        limit = count(max_elements, "max_elements")
        if self._state is None:
            _, elements, labels, evaluate, split = _prepare(
                self._surface, self._bounds, self._chart, limit, self._subdivision, "centered", 2
            )
            with np.errstate(all="ignore"):
                state = _Partition.initial(elements, labels, evaluate, limit)
        else:
            if limit < self._state.checked:
                raise ValueError("max_elements is below the cumulative work already performed")
            state, evaluate, split = self._state, self._evaluate, self._split
        with np.errstate(all="ignore"):
            result, state = _integrate(
                state,
                evaluate,
                depth,
                limit,
                split,
                partial(joint.summarize, self._source._origin),
                joint.priority,
                lambda r: not r.unmet,
                self._previous,
            )
        if self._state is None:
            self._saved = snapshot(self._source)
        self._work = IntegrationWork(
            state.checked,
            state.checked - self._work.elements_checked,
            len(state.values),
            int(state.levels.max()),
        )
        self._state, self._evaluate, self._split = state, evaluate, split
        # NumPy permits owners to re-enable writes even on a read-only
        # array. Keep private copies of the endpoints used on later calls.
        self._previous = replace(
            result,
            centroid=replace(
                result.centroid,
                lower=result.centroid.lower.copy(),
                upper=result.centroid.upper.copy(),
            ),
            inertia=replace(
                result.inertia, lower=result.inertia.lower.copy(), upper=result.inertia.upper.copy()
            ),
        )
        if result.unmet:
            return replace(
                result,
                **{k: replace(getattr(result, k), reason=result.reason) for k in result.unmet},
            )
        return result
