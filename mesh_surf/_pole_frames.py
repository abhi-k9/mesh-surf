"""Scale-free evaluation of cubic corner directions."""

import numpy as np


def _fractions(x, y):
    """Relative contributions of x and y² at a nonzero corner offset."""
    root = np.sqrt(x)
    scale = np.maximum(root, y)
    a, b = (root / scale) ** 2, (y / scale) ** 2
    return a / (a + b), b / (a + b)
