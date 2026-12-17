"""Differential previews of fixed-weight edits in the original chart atlas."""

from collections import ChainMap
from collections.abc import Mapping
from copy import copy
from typing import NamedTuple
from weakref import ref

import numpy as np

from ._support import mesh_windows, panel_windows
from .panel import SplinePanel


def bind_check(move, report):
    """Only a computed result may guard a move. Replacements lose this field."""
    object.__setattr__(report, "_plan", ref(move))
    return report


class _ViewMap(Mapping):
    """Transform entries on demand without copying an entire cage."""

    def __init__(self, source, convert):
        self.source = source
        self.convert = convert
        self.cache = {}

    def __iter__(self):
        return iter(self.source)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        if key not in self.cache:
            if key not in self.source:
                # The source can be a defaultdict. Reading a missing
                # sector in the view must not create it in the cage.
                raise KeyError(key)
            self.cache[key] = self.convert(self.source[key])
        return self.cache[key]


def _geometry(surface, values):
    """Evaluation-only view. Keep the topology but isolate all geometry caches."""
    view = copy(surface)
    view._values = values
    view._control_extrema = None
    if isinstance(surface, SplinePanel):
        view._cells = {}
    else:
        view._nets = {}
        clones = {}

        def isolate(detail):
            if detail.lr is None:
                return detail
            if detail not in clones:
                clone = copy(detail)
                clone.lr = copy(detail.lr)
                clone.lr._nets = {}
                clones[detail] = clone
            return clones[detail]

        view._details = _ViewMap(surface._details, isolate)
        view._in_cell = _ViewMap(surface._in_cell, lambda items: tuple(map(isolate, items)))
    return view


def preview(move):
    if move.stale:
        raise ValueError("stale point move")
    return move._endpoint


def build_endpoint(move):
    values = ChainMap(dict(move._updates), move._owner._values)
    return _geometry(move._owner, values)


class FoldSample(NamedTuple):
    """Minimum signed projected area ratio and earliest minimizing drag fraction."""

    ratio: np.ndarray
    fraction: np.ndarray


def motion_jet(surface, args, side, allow_poles):
    """Local value and matching direction fields, optionally including exact poles."""
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    if isinstance(surface, SplinePanel) or not surface._singular:
        return surface._evaluate(*args, side, 1, local=True)
    return surface._evaluate(*args, side, 1, local=True, output="motion", allow_poles=allow_poles)


def orientation_vectors(surface, args, side, allow_poles):
    return motion_jet(surface, args, side, allow_poles)[1:3]


def fold_sample(move, args, side, allow_poles=False):
    """Minimize the quadratic projected Jacobian along each control segment."""
    with np.errstate(all="ignore"):
        return _fold(*_area_path(move, args, side, allow_poles))


def _fold(n, a, b):
    with np.errstate(all="ignore"):
        linear = np.sum(n * a, axis=-1)
        quadratic = np.sum(n * b, axis=-1)
        endpoint = np.where(linear + quadratic < 0, 1.0, 0.0)
        t = np.where(quadratic > 0, np.clip(-0.5 * linear / quadratic, 0, 1), endpoint)
        ratio = 1 + t * (linear + t * quadratic)
    if not np.isfinite(ratio).all():
        raise ValueError("projected area exceeds floating-point range")
    return FoldSample(ratio, t)


def windows(surface, updates):
    cover = panel_windows if isinstance(surface, SplinePanel) else mesh_windows
    return cover(surface, (key for key, _ in updates))


class _Displacements(Mapping):
    """Return weighted increments on demand for touched cells only."""

    def __init__(self, move):
        self.source = move._owner._values
        self.changes = dict(move._updates)
        self.cache = {}

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        return iter(self.source)

    def __getitem__(self, key):
        if key not in self.cache:
            h = self.source[key]
            delta = np.zeros(4)
            delta[3] = h[3]
            if key in self.changes:
                delta[:3] = self.changes[key][:3] - h[:3]
            self.cache[key] = delta
        return self.cache[key]


def displacement(move):
    if move.stale:
        raise ValueError("stale point move")
    return move._offset_field


def build_displacement(move):
    """D is a rational spline with the same basis as S for every S + tD."""
    field = _geometry(move._owner, _Displacements(move))
    field._origin = np.zeros(3)
    return field


def _area_path(move, args, side, allow_poles):
    """Coefficients of the changing area vector in initial area units."""
    u, v = orientation_vectors(move._owner, args, side, allow_poles)
    a, b = orientation_vectors(displacement(move), args, side, allow_poles)
    x, y = (abs(x).max(axis=-1, keepdims=True) for x in (u, v))
    u, v, du, dv = u / x, v / y, a / x, b / y
    n = np.cross(u, v)
    linear = np.cross(u, dv) + np.cross(du, v)
    quad = np.cross(du, dv)
    length = np.hypot.reduce(n, axis=-1, keepdims=True)
    if not np.all(length > 64 * np.finfo(float).eps):
        raise ValueError("singular initial tangent frame")
    result = tuple(c / length for c in (n, linear, quad))
    if not all(np.isfinite(c).all() for c in result):
        raise ValueError("area path exceeds floating-point range")
    return result


def _fraction(fraction):
    if np.ndim(fraction) or np.iscomplexobj(fraction) or not 0 <= float(fraction) <= 1:
        raise ValueError("fraction must be a scalar in [0,1]")
    return float(fraction)


def area_ratio(move, args, side, allow_poles, fraction):
    t = _fraction(fraction)
    with np.errstate(all="ignore"):
        n, a, b = _area_path(move, args, side, allow_poles)
        ratio = np.hypot.reduce(n + t * (a + t * b), axis=-1)
    if not np.isfinite(ratio).all():
        raise ValueError("area ratio exceeds floating-point range")
    return ratio


def peak_turn(n, linear, quad):
    """Seek interior extrema when the projected area stays positive."""
    scale = n @ n
    p, q = n @ linear / scale, n @ quad / scale
    r, s = np.cross(n, linear) / scale, np.cross(n, quad) / scale
    # tan^2(theta) = t^2 (A + 2Bt + Ct^2) / (1 + pt + qt^2)^2.
    # Strip t and the nonzero denominator from its derivative.
    aa, ab, bb = r @ r, r @ s, s @ s
    coeff = [p * bb - q * ab, 2 * bb + p * ab - q * aa, 3 * ab, aa]
    times = [1.0]
    if np.isfinite(coeff).all():
        times.extend(float(z.real) for z in np.roots(coeff) if 0 < z.real < 1)

    def angle(t):
        return float(np.arctan2(t * np.hypot.reduce(r + t * s), 1 + t * (p + t * q)))

    return max((angle(t), t) for t in times)


def panel_motion_bound(surface, updates, fallback):
    """Convex hull of the extracted fixed-weight displacement field."""
    changes = dict(updates)
    layout = surface._layout
    affected = {i for key in changes for i in layout.incident(key)}
    result = 0.0
    for i in affected:
        keys = layout.support[i]
        data = np.zeros((len(keys), 4))
        for j, k in enumerate(keys):
            old = surface._values[k]
            data[j, 3] = old[3]
            if k in changes:
                data[j, :3] = changes[k][:3] - old[:3]
        h = layout.matrix(i).T @ data
        if not np.isfinite(h).all() or np.any(h[:, 3] <= 0):
            return fallback
        result = max(result, float(np.hypot.reduce(h[:, :3] / h[:, 3:], axis=1).max()))
    return min(result, fallback)


def peak_growth(n, a, b):
    """Seek area maxima at endpoints and real parts of stationary roots."""
    if not np.any(b):
        # A norm of an affine vector is convex.
        return max((1.0, 0.0), (float(np.hypot.reduce(n + a)), 1.0))
    # Scale before forming the quartic to avoid overflow in the dot products.
    size = max(1.0, abs(a).max(), abs(b).max())
    u, v, w = n / size, a / size, b / size
    coeff = [2 * (w @ w), 3 * (v @ w), v @ v + 2 * (u @ w), u @ v]
    times = [0.0, 1.0]
    times.extend(float(r.real) for r in np.roots(coeff) if 0 < r.real < 1)
    return max((float(np.hypot.reduce(n + t * (a + t * b))), t) for t in times)


def _limit(value, name, upper, inclusive=True):
    if np.ndim(value) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a real scalar")
    x = float(value)
    if not (0 <= x <= upper) or (not inclusive and x == upper):
        raise ValueError(f"invalid {name}")
    return x


def motion_limits(max_angle, min_area_ratio, max_area_ratio):
    angle = _limit(max_angle, "max_angle", np.pi / 2)
    area = _limit(min_area_ratio, "min_area_ratio", 1, False)
    cap = np.inf
    if max_area_ratio is not None:
        cap = _limit(max_area_ratio, "max_area_ratio", np.inf, False)
        if cap < 1:
            raise ValueError("max_area_ratio must include the starting area")
    return angle, area, cap
