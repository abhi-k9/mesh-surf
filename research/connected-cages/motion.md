# Checking a control drag

At any native site, `move.normal_rotation(*site, side="++")` returns the smaller oriented-normal separation in radians from zero to π. The angle uses the cross product and dot product to resolve both tiny turns and reversals. Use both one-sided limits at a crease. An undefined normal raises `ValueError`. This query compares the endpoints at the supplied sites. A regular endpoint alone cannot establish a regular path.

## Check the entire path at a site

Use `r = move.fold_sample(*site)`. With weights fixed the tangents vary linearly in the drag fraction. Project their cross product onto the original cross product and divide by its squared length. The result starts at one. Compare both endpoints and any interior minimum of this quadratic. `r.ratio` gives the minimum and `r.fraction` locates it. A nonpositive value indicates loss of orientation in the original tangent plane. A ninety-degree turn can also cause this without a surface singularity. A singular starting parametrization has no such ratio.

`move.affected_windows()` covers all potentially affected panel cells or connected chart sectors. Shared IDs contribute every incident chart. The result can include unchanged points, including outer edges of supports. A no-op returns an empty tuple.

Locally refined chart handles contribute their incident knot cells.
A moving base control or crease can cover a whole sector. A smooth
handle contributes the support of its profile. Each deeper profile
has one quarter of the previous radius. When a deeper handle exists,
the older basis is a difference of profiles. Both are constant on
the inner sixteenth of the older radius, so that core stays fixed.
The motion check can test the remaining band without admitting the
singular point at its center.

At regularized and G2 corners the spoke map can expand the preimage
of a profile. Use the conservative shear bounds in `_support.py` and
remove duplicate interiors before assigning motion boxes. For contact
checks, retain an entire native cell whenever it overlaps a moving
window in positive area. The window and the cell can have different
sizes. See the [weighted mixed-cage experiment](nested.md).

At fixed weights the entire displacement field uses the original rational basis. `move.offset_derivatives(*site)` evaluates this field and its first and second partials directly. Its `point` component is the XYZ displacement. This avoids subtracting nearly equal world positions.

## From site checks to surface bounds

For tangent fields U and V and displacement partials A and B, the oriented area vector is N(t) = N + tL + t²Q, with N = U × V, L = U × B + A × V and Q = A × B. The change is enclosed by the convex hull of zero, L/2 and L + Q. Interval dot products with N bound projected area. Interval cross products with N bound the transverse term of the normal angle. Use a positive projected area lower bound before taking the angle. Each tangent and its corresponding change share a positive scale factor.

`move.check_motion(max_angle=0.2, min_area_ratio=0.65)` requests a turn of at most 0.2 radians and a signed projected area fraction strictly above 0.65. The angle limit ranges from zero through π/2. The ratio threshold can range from zero up to, but excluding, one. The defaults test positive orientation.

`check.issues` locates rectangles where a limit is unconfirmed. Each `MotionIssue` carries its chart, native bounds and both numerical limits. A panel uses chart `None`.

Use `max_depth` to quarter only unresolved rectangles. Each child inherits its parent's independent bounds. `boxes_checked` counts initial and child tests across all charts, capped by `max_boxes` (4096 by default). The default depth is zero. If the initial cover exceeds the cap the result stays unresolved with zero checks. Look for `budget_exhausted` before increasing the work limit.

An in-plane quarter turn of a square gives projected ratio 1 − 2t + 2t². The middle Bernstein coefficient is zero but the actual minimum is 1/2. The implementation also minimizes a quadratic built from the two interval coefficient lower bounds. Both time factors are nonnegative on the path, so the stronger lower bound is safe up to numerical roundoff.

Set `max_probes=20` to seek a measured violation in unresolved rectangles. `witness` gives the chart, UV pair, inward side, path fraction, reason and value. After testing the projected minimum, probes examine the endpoint and stationary candidates of the squared tangent of the turn. Clearing the positive projected denominator leaves a cubic. The numerical roots supply candidate times for measurement only. A missing witness leaves an unresolved bound unresolved.

## Weighted cage audit

Run `PYTHONPATH=. python research/connected-cages/motion.py --audit`. A compact normal drag of 0.005 on a weighted cube uses a 0.15 radian turn limit and 0.75 projected area threshold. Check the enclosures against cross products of interpolated endpoint tangents at 49 × 49 sites and 17 time samples.

| Corner rule | Sampled peak | Initial upper angle | Depth 3 upper angle | Boxes checked |
| --- | ---: | ---: | ---: | ---: |
| Cubic | 0.12736 | 0.26515 | 0.14955 | 116 |
| Regular | 0.12736 | 0.22608 | 0.14927 | 108 |
| G² | 0.13498 | 0.18514 | 0.14982 | 72 |

All three checks clear after adaptive subdivision. The script also tests a collapsing flat square with identical endpoint normals. Sampling supplies a lower estimate of the maximum angle. The upper estimates use floating-point interval arithmetic with numerical margins and no directed rounding. A clear result concerns the affected regions along a straight drag. It gives no global injectivity guarantee.

## Shorten a drag

`move.scaled(fraction)` previews a fraction between zero and one from the original cage. This scales every requested offset, including zero offsets at pins. The preview recomputes residuals after rounding. Check the shortened move with its own guard.

Use `total_boxes` with `limit_motion` for a combined search budget. The per-trial `max_boxes` still applies. A global budget stop returns the best confirmed prefix found so far and sets `budget_exhausted`.

For unresolved angle bounds with positive area, restrict the two time polynomials together to sixteen equal spans. Each quadratic ordinate with positive projected coefficient supplies an angle bound via the matching transverse coefficient. Convexity bounds the whole span. A failed temporal test falls back to the original independent extrema.

## Accuracy of a shortened drag

The same audit maps the unit square basis vectors to (−1,1,1) and (−1,−1,0). The turn peaks at π/4 halfway through the drag. The bound was 0.81173 radians with eight time spans. Sixteen gave 0.79045 radians. For a 0.7 radian limit the exact first crossing is 0.37879425 of the drag. Twelve bisections return a confirmed fraction of 0.37866211 with 13 box checks.

In a separate move the projected area ratio at the critical corner is 1 − 2t. Requiring strictly more than one quarter means the fraction must stay below 0.375. Shared budgets of 1, 4, 9 and 13 checks give fractions of 0, 0.25, 0.37109375 and 0.37475586 respectively. A zero result can be a consequence of the work budget.

The path probes form tangent changes directly from the weighted displacement field. This can resolve an increment even if subtracting the rounded endpoint derivatives would give zero. For very small angle limits the interval roundoff margin can still prevent a clear result.

## Randomized enclosure checks

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/connected-cages/swept.py --audit`. Forty fixed-seed edits cover weighted refined panels, shared mixed-cage crease and edge controls, and compact controls on three cube corner rules. For each tested chart compare with 96 parameter pairs on two sides and 17 drag fractions. Interior triple knots occur explicitly in the sample set. The test checks the full position, angle and area limits against these observations. The grid alone cannot prove a bound.

The initial implementation with a 0.4 radian limit gave the following numbers of clear checks out of eight per group.

| Group | Depth 1 | Depth 3 |
| --- | ---: | ---: |
| Panel | 0 | 8 |
| Shared | 1 | 5 |
| Cubic | 5 | 5 |
| Regular | 7 | 8 |
| G² | 6 | 6 |

The panel result shows how interval width can dominate even for small movements. An unresolved result at shallow depth is a reason to refine or inspect a witness.

## Retain the common weight

For a fixed-weight move the old surface and the displacement have the same positive denominator W at each parameter. Multiplying both pairs of tangents by W scales both cross products by W². The projected area ratio and normal angle stay unchanged. This removes the last independent interval division by W from each tangent. On cells without auxiliary profiles, use the convex hull of projected coefficients for the position term.

The three cube cases together used 296 rectangle checks instead of 328 at depth 3. The maximum reported angle can increase within the requested tolerance because an earlier successful cell no longer needs subdivision. On the forty randomized edits one more panel resolved at depth 1. The same 32 of 40 checks cleared at depth 3. The remaining eight need closer inspection. A failure to establish the requested bounds alone cannot distinguish a violation from an inconclusive enclosure.

The follow-up at depth 6 resolves all eight remaining cases. Three shared edits and one cubic edit clear with finer subdivision. Two cubic and two G² cases each have an endpoint witness above the requested 0.4 radians on a triple knot. The audit re-evaluates the normal separation at each reported site and side. This is evidence for the seeded cases only. Other edits may stay unresolved at any finite depth.
