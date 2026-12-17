# Moving a selection with area and length limits

Use fixed sites to display fast previews while dragging. Check the
affected rectangles on the actual plan before committing. The latter
step includes effects of rounding the control updates.

```python
import numpy as np
from mesh_surf import InfluenceField, SplinePanel

u, v = np.mgrid[:6, :6]
cage = np.stack((u, v, 0.05 * u * v), axis=-1)
s = SplinePanel(cage, degree=2, weights=1 + 0.02 * u)
field = InfluenceField(s, [14, 15])
grid = field.translation_sites(*np.mgrid[0.2:0.8:17j, 0.2:0.8:17j])
d = [0.0, 0.0, 0.4]
preview = grid.extrema(d)
print(preview.max_angle.max(), preview.min_area_ratio.min())
limited = grid.limit_motion(
    d, max_angle=0.2, max_area_ratio=1.1, min_stretch=0.9,
    max_stretch=1.1, max_depth=2, keep_regions=True,
)
print(limited.fraction, limited.check.stretch_upper)
if limited.fraction > 0 and limited.check.clear:
    limited.apply()
```

The example checks only local differential distortion. Check for
collisions separately when distant sheets could touch. A committed
edit invalidates the field, its prepared sites and the motion check.

## Why the bounds work

At a sample the selected basis sum is F. A common XYZ increment d
changes the surface to S + Fd. Write g for its physical tangent
gradient and n for the starting unit normal. Relative to the initial
area, the moving area vector is

    A(t) = n + t ((g · d)n − (n · d)g).

The squared length of A is a quadratic. Its minimum occurs at an endpoint
or the orthogonal projection of the origin onto the segment. The signed
projection A · n varies linearly. These observations give inexpensive
candidate limits at prepared sites. A sample can miss the support of
an entire edit. The audit includes such a case.

For a rounded plan, let U contain the two original partials and B their
changes. For any parameter direction x with |Ux| = 1,

    |(U + tB)x|² = 1 + t h − t(1 − t) q
    h = |(U + B)x|² − 1
    q = |Bx|².

The maximum is bounded by the endpoints because q ≥ 0. For a lower
bound, minimize the quadratic using a lower bound on h and an upper
bound on q. The implementation also bounds the linear and quadratic
terms separately. Their intersection can tighten the minimum.

The checker uses derivative intervals on each UV rectangle and
bounds the generalized eigenvalues of the changing metric relative
to UᵀU. A common shear of the UV basis reduces cancellation on narrow
frames. It changes neither the physical stretches nor the orientation.
Roundoff margins provide numerical bounds. Nearly singular frames can
remain unresolved. A failing check with no measured witness may need
more subdivision. For cubic poles the sampled spoke frame alone cannot
bound lengths on every approach.

## Reproducing the measurements

With the package installed, run
`OPENBLAS_NUM_THREADS=1 python research/connected-cages/translations.py --audit --benchmark`.

The benchmark uses a base control and a compact handle on a weighted
triangle. It compares `field.translation_response` with `sites.response`
on a fixed grid in one chart. After warming the spline, each round
times preparation and eight individual translations in alternating
order. Values are medians of seven rounds on one Linux worker, in ms.
Preparation is paid once for fixed sites on one revision.

| Sample grid | Prepare sites | Direct per trial | Prepared per trial |
| --- | ---: | ---: | ---: |
| 16 × 16 | 1.550 | 1.945 | 0.114 |
| 32 × 32 | 3.158 | 3.707 | 0.335 |
| 64 × 64 | 9.142 | 11.545 | 1.249 |

Timing depends on hardware, grid shape and geometry. These figures
cover the sampled normal and area response. They exclude the adaptive
motion guard, collision checks and rendering. The audit checks correctness
independently of timing.
