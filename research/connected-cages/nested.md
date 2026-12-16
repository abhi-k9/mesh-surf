# Motion after nested local edits

Two compact edits at a weighted triangle center leave the three
incident charts with small polynomial spans around their common pole.
The displacement of a rigid drag can have a simpler active support.
Build both fields on the union of their breakpoints before comparing
weights. The weights must still agree exactly.

Subtract independent constant translations in homogeneous coordinates
from the original and displacement nets. Neither affects the partials.
Use a common spatial scale for both fields. The roundoff allowance
retains the original coordinate scale and the mixed product of the base
error with the local change. Reject an ill-conditioned span rather than
assuming a missing direction is a pole.

The reproduction in PR #301 had 40 inconclusive boxes at depth nine.
With matching roots and local scaling, the same shift clears in 108
boxes. Moving all controls to their negatives plus a common translation
still fails because the path collapses midway.

### Starting at the profile knots

Pass `split_profiles=True` to `move.check_motion` to start at the
polynomial spans of each active compact detail. A replacement cover
must fit the remaining `max_boxes` in full. Otherwise, the original
rectangle stays in the queue and `budget_exhausted` is set. Every
initial span counts as one box and `max_depth` counts further adaptive
subdivision. The separate `allow_poles` choice still defaults to false.

## Weighted triangle-center experiment

Run `python research/connected-cages/nested.py --audit` with the package
installed. Each new handle has a quarter of the previous radius. The
test reduces the vertical edit by sixteen since spoke displacement is
quadratic in distance near the singularity. It compares the projected
area and normal bounds against a geometric grid on all three sectors.
The minimum area ratio requested is 0.95. The maximum turn is 0.05 radians.

| Handles | Motion boxes | Largest sampled turn | Upper bound | With `tighten=True` | Affected pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48 | 0.000377 | 0.038321 | 0.000417 | 23 |
| 2 | 48 | 0.000419 | 0.024477 | 0.000473 | 27 |
| 5 | 48 | 0.000505 | 0.039047 | 0.000561 | 43 |
| 8 | 48 | 0.000510 | 0.040927 | 0.000562 | 61 |

The innermost handle has three incident charts. In each chart its
support has side length `4**(-level)` and splits into 4 × 4 spans.
That gives 48 initial motion boxes at each tested depth. With full
quadrant covers the eight-handle check used 372 boxes and visited
1,638 contact pairs. Restricting the covers leaves the angular bounds
unchanged in this experiment. These are work counts for this edit.
Other motions can require adaptive subdivision, and self-contact checks
still compare the moving part with stationary geometry.

The upper bounds in the table are rounded upward. By default, the
motion check can accept a cell as soon as the requested design limits
are met. With `tighten=True`, additional time and polynomial bounds
are tried even on accepted cells. Both modes visit the same number
of boxes in these examples. Tightening increases work per box.

The contact check uses a model-space tolerance of 1e-12 and includes
neighbors. A positive clearance requirement can exceed the spacing of
two intrinsically disjoint cells near a singular pole. At 1e-8, a
rigid translation of the eight-handle case has unresolved separation
pairs. This is a reason to inspect the model tolerance, even if the
orientation guard is clear. The bounds are numerical and can remain
inconclusive under severe conditioning or very deep edits.
