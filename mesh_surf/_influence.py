"""Scalar fields for interactive control selection."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ._motion import _geometry, orientation_vectors
from ._patch import unit_normal
from ._selection import TranslationSites, _response, _translation
from ._spatial import selection
from ._support import mesh_windows, panel_windows
from .panel import SplinePanel


class _Indicator(Mapping):
    """Lift selection coefficients to the existing rational geometry evaluator."""

    def __init__(self, surface, selected):
        self.values_by_key = surface._values
        self.selected = selected
        self.cache = {}

    def __iter__(self):
        return iter(self.values_by_key)

    def __len__(self):
        return len(self.values_by_key)

    def __getitem__(self, key):
        if key not in self.cache:
            w = self.values_by_key[key][3]
            self.cache[key] = np.array([w if key in self.selected else 0.0, 0.0, 0.0, w])
        return self.cache[key]


class InfluenceDerivatives(NamedTuple):
    """Scalar field and five native derivatives at broadcast sites."""

    value: np.ndarray
    du: np.ndarray
    dv: np.ndarray
    duu: np.ndarray
    duv: np.ndarray
    dvv: np.ndarray


class InfluenceField:
    """Sum of the rational basis functions of a set of active control IDs.

    The result is the fraction of a common control translation received
    at each site. Rebuild the field after editing the source surface.
    """

    def __init__(self, surface, controls):
        selection(surface, None)
        key = surface._key if isinstance(surface, SplinePanel) else surface._control
        selected = {key(i): int(i) for i in controls}
        keys = selected.keys()
        self._controls = tuple(selected.values())
        self._surface = surface
        self._revision = surface._revision
        self._keys = frozenset(keys)
        self._field = _geometry(surface, _Indicator(surface, self._keys))
        self._field._origin = np.zeros(3)

    @property
    def stale(self):
        return self._surface._revision is not self._revision

    def _check(self):
        if self.stale:
            raise ValueError("stale influence field")

    @property
    def controls(self):
        """Selected IDs in first occurrence order."""
        return self._controls

    def plan_translation(self, translation):
        """Plan the rounded control changes for a common XYZ translation."""
        from ._move import plan_control_moves

        self._check()
        if not self.controls:
            raise ValueError("cannot move an empty selection")
        d = _translation(translation)
        return plan_control_moves(self._surface, dict.fromkeys(self.controls, d), relative=True)

    def value(self, *args, side="++"):
        """Total influence at broadcast sites in one native chart."""
        self._check()
        return self._field.point(*args, side=side)[..., 0]

    def derivatives(self, *args, side="++"):
        """Total influence and its one-sided native partials."""
        self._check()
        jet = self._field.derivatives(*args, side=side)
        return InfluenceDerivatives(*(x[..., 0] for x in jet))

    def windows(self):
        """Conservative combined cover of the selection across shared seams."""
        self._check()
        cover = panel_windows if isinstance(self._surface, SplinePanel) else mesh_windows
        return cover(self._surface, self._keys)

    def _response(self, args, side, allow_poles, *, with_value=False):
        self._check()
        a, b = orientation_vectors(self._surface, args, side, allow_poles)
        if with_value and (
            not allow_poles or isinstance(self._surface, SplinePanel) or not self._surface._singular
        ):
            value, da, db = self._field._evaluate(*args, side, 1, local=True)
            value = value[..., 0].copy()
        else:
            da, db = orientation_vectors(self._field, args, side, allow_poles)
            if with_value:
                value = self.value(*args, side=side).copy()
        n = unit_normal(a, b)
        x, y = abs(a).max(axis=-1, keepdims=True), abs(b).max(axis=-1, keepdims=True)
        u, v = a / x, b / y
        det = np.hypot.reduce(np.cross(u, v), axis=-1, keepdims=True)
        # Dual tangents solve grad.a = da and grad.b = db without
        # subtracting nearly equal Gram determinant terms.
        gradient = ((da[..., :1] / x) * np.cross(v, n) + (db[..., :1] / y) * np.cross(n, u)) / det
        if with_value:
            return gradient, n, value
        return gradient, n

    def gradient(self, *args, side="++", allow_poles=False):
        """Model-space gradient tangent to the surface, in inverse length units."""
        return self._response(args, side, allow_poles)[0]

    def normal_jacobian(self, *args, side="++", allow_poles=False):
        """Map one shared XYZ increment to first-order unit-normal change."""
        g, n = self._response(args, side, allow_poles)
        return -g[..., :, None] * n[..., None, :]

    def translation_sites(self, *args, side="++", allow_poles=False):
        """Prepare fixed sites for repeated common translations."""
        return TranslationSites(self, *args, side=side, allow_poles=allow_poles)

    def translation_response(self, *args, translation, side="++", allow_poles=False):
        """Compute the finite normal and area response at the queried sites.

        For displacement d and total influence F, the surface becomes
        S + F d. The term quadratic in d vanishes in the cross product.
        This evaluates the specified translation before any control rounding.
        A singular or numerically unresolved endpoint raises ValueError.
        """
        d = _translation(translation)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                g, n = self._response(args, side, allow_poles)
                return _response(g, n, d)
        except FloatingPointError as exc:
            raise ValueError("translation response exceeds floating-point range") from exc
