# Checking injectivity at cubic poles

Write a rational cell as X/W with W positive. Its u partial has
numerator W X_u − X W_u. Grouping equal Bernstein indices in the
antisymmetric products gives degree (2p−2, 2q). For u indices i > k,
the chord is X_i W_k − X_k W_i and its coefficient includes i−k.
The v index is the sum of the two original v indices.

The four repeated controls next to an extraordinary vertex give exact
zero terms. Removing them from a directional test is safe only if each
parameter line used to form a chord still has positive projected length.
Require at least one nonzero coefficient on each parallel boundary.
The positive interior Bernstein functions then cover every interior line.
Reject unexplained zero sums and directions too small for the numerical
padding. This is a sufficient floating-point test.

A control move with fixed weights makes each tangent affine in time.
A separating functional positive on every live generator at both ends
has a positive integral on each nontrivial monotone chord throughout the
drag. This condition tests injectivity independently of differential
regularity. It does not assign an ordinary Jacobian at a singular pole.

Run `python research/connected-cages/poles.py --audit` with the package installed to exercise valences 3, 5, 6, 7, 8 and 12. Each weighted fan receives a small central drag and a separate move that collapses midway. With only the directional chord test, the small edit remains undecided on fans of valence 6 and above at depth two.

For a pair sharing an edge, use a path that first reaches the edge,
then follows the edge, then goes into the second chart. Only derivatives
on the edge need to qualify for the middle segment. For a pair sharing
only a vertex, test all rational position rays from that vertex. The
combined tests resolve the small edits in all six weighted fan cases.
Neither test allows coincident sites away from the intrinsic join.

## Motion across a singular cubic corner

The weighted Jacobian N is the cross product of the weighted tangent
nets. On a cubic cell its bidegree is (10,10). The five coefficients
at (0,0), (1,0), (2,0), (0,1) and (0,2) vanish in coordinates measured
from a pole with a repeated two-by-two block. All other coefficients
must project strictly positively on one axis for this test.

With weights fixed, the change in N is quadratic in the drag fraction.
Compare the magnitude of each Bernstein control of this change to the
corresponding projected initial coefficient. If the largest ratio r is
below one, the projected area ratio is at least 1−r and normal rotation
is at most asin(r). The bound holds anywhere except the singular corner
and extends to the limiting directions. Native area there is still zero.

Use `move.check_motion(allow_poles=True)` to permit the built-in singular cubic corners during a guard. The default remains strict. The option does not authorize any other Jacobian collapse. A failed coefficient test leaves the ordinary interval checks in force.

On regular children of a pole sector the same coefficient check requires strictly positive support on all rows. In the raised triangular face regression, isolating the cubic profile spans at depth three suffices. Subdivision counts still obey `max_boxes`.

For a large uniform change in area, remove a scalar multiple of each
initial Jacobian before bounding the remaining change. The scalar contributes
to projected area but cannot produce transverse motion. Minimizing the
quadratic lower envelope in time recovers a minimum area ratio of one half
for a planar quarter turn along straight control segments.

At the pole itself, `move.fold_sample(chart, u, v, allow_poles=True)` uses the oriented second partials of the two spokes. The reported ratio concerns the leading frame of an interior approach. Along a boundary, the leading projected area ratio can differ. The whole-region check includes all approaches.

## Normal variation

Pass `allow_poles=True` to `normal_cone` or `normal_cones` for limiting
normal bounds. Check `bounded` for a finite half-angle and `regular` when
a nonsingular native parametrization is required. `contains_pole` marks
a known cubic singularity independently of the requested policy.

`view.tessellate(normal_tolerance=1.0, bound_normals=True, allow_poles=True)` enables limiting-angle enclosures for trimmed cubic meshes. With the strict default, a known zero-rank corner still reports `singular_parameter`. Inspect `reason` and `normal_bound` on every mesh.

`synchronize_trims` and `tessellate_to_properties` accept the same `allow_poles` option together with `bound_normals=True`. The option applies to both synchronized sides or all passes in a physical tolerance search. It leaves chord, gap and physical error thresholds unchanged.

## Aiming a shared normal

The audit rotates the central tangent plane of each weighted fan toward
a unit target obtained by adding (0.01, 0.01, 0) to its initial normal
and renormalizing. It holds the point fixed and compares the target
across every incident chart. It also samples each half-cell on a
logarithmic grid including both spokes, checks the angle against the
initial cone and compares endpoint turn with the whole-drag bound.
All six cases require a projected area ratio above 0.95 and a turn
below 0.1 radians with at most one level of spatial subdivision.
A separate drag that collapses midway must fail both motion and
self-contact checks.

### Windows spanning compact detail knots

A native root can include several cubic spans after a handle moves.
The pole-aware normal bound clips each active support to the native
root and partitions it at the profile breakpoints. It reuses each
weighted Jacobian net across the windows in a query. It restricts the
normal polynomial and its numerical error weights together. If these
weights risk underflow on a spoke, the wider parent bound remains valid.
A full chart query can therefore visit several polynomial pieces even
when `boxes_checked` is one. That count measures requested and adaptive
rectangles. The method can still be inconclusive for very narrow,
highly distorted or nearly degenerate geometry.
