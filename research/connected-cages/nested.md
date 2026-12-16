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
