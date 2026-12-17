"""Directional response of a common translation at fixed native samples."""

from typing import NamedTuple

import numpy as np


class TranslationResponse(NamedTuple):
    """Sampled endpoint response to one common control displacement.

    Ratios use the starting oriented area vector. Rotation is in radians.
    At opted-in cubic poles the area vector uses limiting spokes.
    """

    normal: np.ndarray
    projected_area_ratio: np.ndarray
    area_ratio: np.ndarray
    angle: np.ndarray


def _translation(translation):
    if np.iscomplexobj(translation):
        raise ValueError("translation must be a finite XYZ displacement")
    d = np.asarray(translation, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all():
        raise ValueError("translation must be a finite XYZ displacement")
    return d


def _response(g, n, d):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        projection = 1 + np.sum(g * d, axis=-1)
        transverse = -np.sum(n * d, axis=-1, keepdims=True) * g
        vector = projection[..., None] * n + transverse
        area = np.hypot.reduce(vector, axis=-1)
        scale = 1 + np.hypot.reduce(g, axis=-1) * np.hypot.reduce(d)
        if np.any(area <= 128 * np.finfo(float).eps * scale):
            raise ValueError("singular or unresolved translated tangent frame")
        angle = np.arctan2(np.hypot.reduce(transverse, axis=-1), projection)
        return TranslationResponse(vector / area[..., None], projection, area, angle)


class TranslationSites:
    """Response of one selection at a fixed grid of sites on one chart."""

    def __init__(self, field, *args, side="++", allow_poles=False):
        self._field = field
        self._gradient, self._normal = field._response(args, side, allow_poles)

    @property
    def stale(self):
        return self._field.stale

    def response(self, translation):
        """Evaluate a common increment without reevaluating the spline."""
        self._field._check()
        try:
            return _response(self._gradient, self._normal, _translation(translation))
        except FloatingPointError as exc:
            raise ValueError("translation response exceeds floating-point range") from exc
