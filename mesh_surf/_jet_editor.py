"""Constrain positions and their native partials using fixed rational weights."""

from dataclasses import dataclass

import numpy as np

from ._angles import unit_direction
from ._basis_jet import tangent_components
from ._bezier import Derivatives
from ._move import _key, _LinearEditor
from ._patch import unit_normal
from .panel import SplinePanel
from .spline_mesh import SplineMesh


@dataclass(frozen=True)
class JetConstraint:
    """One XYZ quantity to prescribe at a scalar surface parameter."""

    site: tuple
    component: str = "point"
    side: str = "++"

    def __post_init__(self):
        object.__setattr__(self, "site", tuple(self.site))
        if self.component not in (*Derivatives._fields, "tangent_u", "tangent_v"):
            raise ValueError(
                "component must be point, du, dv, duu, duv, dvv, tangent_u or tangent_v"
            )
        if self.side not in ("++", "+-", "-+", "--"):
            raise ValueError("invalid derivative side")


@dataclass(frozen=True)
class ControlConstraint:
    """XYZ target for one active control in a mixed editing system."""

    control: int


def _component(surface, constraint):
    name = constraint.component
    if name in ("tangent_u", "tangent_v"):
        return tangent_components(surface, constraint.site)[int(name == "tangent_v")]
    return name, 1.0


class JetEditor(_LinearEditor):
    """Prepare mixed point and derivative constraints for repeated previews."""

    def __init__(self, surface, constraints, *, controls=None, stiffness=None):
        if not isinstance(surface, (SplineMesh, SplinePanel)):
            raise TypeError("expected a SplineMesh or SplinePanel")
        specs = tuple(constraints)
        if not specs or any(not isinstance(c, (JetConstraint, ControlConstraint)) for c in specs):
            raise ValueError("expected position, derivative or control constraints")
        width = 3 if isinstance(surface, SplineMesh) else 2
        cache = {}
        rows = []
        for c in specs:
            if isinstance(c, ControlConstraint):
                _key(surface, c.control)
                rows.append({c.control: 1.0})
                continue
            if len(c.site) != width or any(np.ndim(x) for x in c.site):
                raise ValueError("expected a scalar native site")
            key = c.site, c.side
            if key not in cache:
                cache[key] = surface.basis_derivatives(*c.site, side=c.side)
            name, sign = _component(surface, c)
            field = "value" if name == "point" else name
            rows.append(
                {i: sign * v for i, r in cache[key].items() if (v := getattr(r, field)) != 0.0}
            )
        self._constraints = specs
        super().__init__(surface, rows, controls, stiffness)

    @property
    def constraints(self):
        return self._constraints

    def _initial_targets(self):
        cache = {}
        targets = []
        for c in self._constraints:
            if isinstance(c, ControlConstraint):
                h = self._surface._values[_key(self._surface, c.control)]
                targets.append(self._surface._origin + h[:3] / h[3])
                continue
            key = c.site, c.side
            if key not in cache:
                cache[key] = self._surface.derivatives(*c.site, side=c.side)
            name, sign = _component(self._surface, c)
            targets.append(sign * getattr(cache[key], name))
        return np.asarray(targets)


class SiteEditor(JetEditor):
    """Prepare one jet for repeated edits.

    With order=1, allow_poles uses the two tangent_frame vectors, including
    the oriented second partials at built-in cubic singularities.
    """

    def __init__(
        self,
        surface,
        site,
        *,
        order=1,
        side="++",
        controls=None,
        stiffness=None,
        pins=(),
        allow_poles=False,
    ):
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if not isinstance(allow_poles, (bool, np.bool_)):
            raise TypeError("allow_poles must be boolean")
        if allow_poles and order != 1:
            raise ValueError("allow_poles requires order=1")
        self._order = order
        self._site = tuple(site)
        self._side = side
        fields = Derivatives._fields[: 3 if order == 1 else 6]
        if allow_poles:
            fields = ("point", "tangent_u", "tangent_v")
        specs = [JetConstraint(self._site, k, side) for k in fields]
        self._count = len(specs)
        specs.extend(pins)
        super().__init__(surface, specs, controls=controls, stiffness=stiffness)

    def plan(self, targets, *, relative=False):
        """Supply the selected jet only. Extra pins retain their original values."""
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (self._count, 3):
            raise ValueError("expected one target per selected site component")
        n = len(self.constraints) - self._count
        if n:
            if relative:
                tail = np.zeros((n, 3))
            else:
                self._current()
                tail = self._points[self._count :]
            targets = np.vstack((targets, tail))
        return super().plan(targets, relative=relative)

    def plan_offset(self, offset):
        """Translate the selected point while preserving the selected partials."""
        delta = np.asarray(offset, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("offset must be a finite 3-vector")
        target = np.zeros((self._count, 3))
        target[0] = delta
        return self.plan(target, relative=True)

    def _current(self):
        if self.stale:
            raise ValueError("stale site editor")
        if self._points is None:
            self._points = self._initial_targets()
        return self._points[: self._count]

    def plan_rotation(self, axis, angle):
        """Rotate the selected derivatives about a fixed point. Angle in radians."""
        if np.ndim(angle) or np.iscomplexobj(angle) or not np.isfinite(float(angle)):
            raise ValueError("angle must be a finite scalar")
        angle = float(angle)
        n = unit_direction(axis)
        initial = self._current()
        delta = np.zeros_like(initial)
        cross = np.cross(n, initial[1:])
        # Rodrigues in incremental form avoids cancellation for tiny turns.
        delta[1:] = np.sin(angle) * cross + 2 * np.sin(angle / 2) ** 2 * np.cross(n, cross)
        return self.plan(delta, relative=True)

    def plan_normal(self, direction):
        """Align the normal by a shortest rotation, with a fixed site position."""
        initial = self._current()
        source = unit_normal(initial[1], initial[2])
        target = unit_direction(direction)
        axis = np.cross(source, target)
        sine = np.hypot.reduce(axis)
        cosine = source @ target
        if sine == 0:
            # Pick the native u tangent as the axis of a half turn.
            axis = initial[1]
        return self.plan_rotation(axis, np.arctan2(sine, cosine))

    def plan_curvature(self, form):
        """Set a symmetric 2 by 2 curvature matrix in the native orthonormal frame."""
        if self._order != 2:
            raise ValueError("curvature editing requires order=2")
        if np.iscomplexobj(form):
            raise ValueError("curvature matrix must be real")
        form = np.asarray(form, dtype=float)
        if (
            form.shape != (2, 2)
            or not np.isfinite(form).all()
            or not np.allclose(form, form.T, rtol=1e-13, atol=0)
        ):
            raise ValueError("expected a finite symmetric 2 by 2 curvature matrix")
        initial = self._current()
        a, b = initial[1:3]
        n = unit_normal(a, b)
        x = unit_direction(a)
        basis = np.stack([x, np.cross(n, x)])
        tangents = basis @ initial[1:3].T
        # Pull the orthonormal curvature form back to the native chart.
        native = tangents.T @ form @ tangents
        delta = np.zeros_like(initial)
        offset = native[[0, 0, 1], [0, 1, 1]] - initial[3:6] @ n
        delta[3:6] = offset[:, None] * n
        return self.plan(delta, relative=True)

    def plan_principal(self, first, second, *, direction=None):
        """Set principal curvatures with first along a projected XYZ direction."""
        if np.ndim(first) or np.ndim(second) or np.iscomplexobj([first, second]):
            raise ValueError("principal curvatures must be real scalars")
        k = np.asarray([first, second], dtype=float)
        if not np.isfinite(k).all():
            raise ValueError("principal curvatures must be finite")
        if direction is None or k[0] == k[1]:
            return self.plan_curvature(np.diag(k))
        a, b = self._current()[1:3]
        x = unit_direction(a)
        y = np.cross(unit_normal(a, b), x)
        d = unit_direction(direction)
        axis = np.array([x @ d, y @ d])
        length = np.hypot.reduce(axis)
        if length <= 64 * np.finfo(float).eps:
            raise ValueError("direction has no usable tangent projection")
        axis /= length
        orthogonal = np.array([-axis[1], axis[0]])
        return self.plan_curvature(
            k[0] * np.outer(axis, axis) + k[1] * np.outer(orthogonal, orthogonal)
        )
