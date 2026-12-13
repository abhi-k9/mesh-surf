"""Scalar results derived from numerical enclosures."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalarBounds:
    """An interval in the physical units of the requested quantity."""

    lower: float
    upper: float
    elements_checked: int
    reason: str | None = None

    @property
    def width(self):
        return self.upper - self.lower

    @property
    def converged(self):
        return self.reason is None

    def error_interval(self, value):
        """Lower and upper absolute discrepancies from a finite value."""
        if np.ndim(value) or np.iscomplexobj(value) or not np.isfinite(float(value)):
            raise ValueError("value must be a finite scalar")
        value = float(value)
        lo = max(0.0, self.lower - value, value - self.upper)
        hi = max(self.upper - value, value - self.lower)
        with np.errstate(all="ignore"):
            return float(np.nextafter(lo, 0.0)), float(np.nextafter(hi, np.inf))


def sheet_mass(area, density):
    lo = float(np.nextafter(area.lower * density, 0.0))
    hi = float(np.nextafter(area.upper * density, np.inf))
    return ScalarBounds(
        lo, hi, area.elements_checked, None if np.isfinite(hi) else "unresolved_mass"
    )
