"""Joint adaptive integration of surface properties."""

from dataclasses import dataclass, replace

import numpy as np

from . import _centroid, _inertia_bounds
from ._area import AreaBounds, _area_summary, _area_width, _inertia_options, _integral
from ._scalar import ScalarBounds, sheet_mass


@dataclass(frozen=True, eq=False)
class SurfaceProperties:
    """Surface enclosures using a single adaptive partition and evaluation budget."""

    area: AreaBounds
    mass: ScalarBounds
    centroid: _centroid.CentroidBounds
    inertia: _inertia_bounds.InertiaBounds
    unmet: tuple[str, ...]
    reason: str | None = None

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
        inertia = _inertia_bounds.summarize(
            origin,
            self.about,
            self.density,
            values,
            checked,
            previous.inertia if previous else None,
            local=local,
        )
        mass = sheet_mass(area, self.density)
        entries = {"area": area, "mass": mass, "centroid": center, "inertia": inertia}
        self.active = tuple(k for k, t in self.targets.items() if entries[k].width > t)
        # Use a dimensionless ratio so model units cannot dominate a joint
        # decision. Normalize before weighting to handle extreme targets.
        ratios = {k: entries[k].width / self.targets[k] for k in self.active}
        worst = max(ratios.values(), default=1.0)
        self.weights = {
            k: r / worst if np.isfinite(worst) else float(np.isinf(r)) for k, r in ratios.items()
        }
        return SurfaceProperties(
            area, mass, center, inertia, self.active, center.reason or inertia.reason or mass.reason
        )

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
    max_depth=8,
    max_elements=100000,
    subdivision="quarters",
):
    """Compute area, mass, centroid and inertia together with separate absolute width targets."""
    targets = {
        "area": area_tolerance,
        "mass": mass_tolerance,
        "centroid": centroid_tolerance,
        "inertia": inertia_tolerance,
    }
    joint = _Joint(about, density, targets)
    result = _integral(
        surface,
        bounds,
        chart,
        None,
        max_depth,
        max_elements,
        subdivision,
        "centered",
        order=2,
        joint=joint,
    )
    if result.unmet:
        return replace(
            result, **{k: replace(getattr(result, k), reason=result.reason) for k in result.unmet}
        )
    return result
