# Bounding spline normal error

For each oriented stored facet, restrict the homogeneous Bézier fields to the intersection of its UV bounding rectangle with each active knot cell. Rational differentiation gives component intervals for both tangents, including compact mesh edits. Positive rescaling before the cross product limits dependence on native axis units. Expand the resulting box for roundoff. If it contains zero, the regularity test is inconclusive and the upper angle is infinite.

Against the stored unit facet normal, the tangent cross product has a lower axial projection and an upper transverse length. In the forward half-space their atan2 gives an upper angle. Outside it π is always safe for a regular field. Take the maximum over all cells and the seven measured sites. The method is numerical and does not implement directed rounding.

The [degree-six extrusion](angles.md#a-missed-angular-peak) passes a seven-site check at 0.001 radians. The new test rejects the initial triangles, refines, and checks the result against independent polynomial slopes at 43 locations per triangle. It also checks a crease whose two constant normal fields must stay separate.

## Tighter forward cones

A circular cone of half-angle below π/2 is convex. Compute the largest angle of the eight corners of the padded cross-product box, retaining each corner's axial and transverse components together. For vectors (x,0,1), 1 ≤ x ≤ 2, with reference direction (1,0,1), this gives atan(1/3) instead of atan(1/2). A rational quarter cylinder at 0.15 radians and chord tolerance 0.1 used 352 triangles versus 392 with separate extrema. Tighter tests can also change diagonal choices, so triangle counts need not decrease monotonically.

## Virtual subdivision

When samples pass but the box fails, test four UV children against the same facet once before inserting real vertices. Only use exactly representable midpoints so the children cover the original triangle. Rejecting that shortcut leaves the original bound in place. The cylinder above passed within a 128-triangle budget.

## Derivative work

Normal checks use only position and the first two partials. An angular-only snapshot therefore requests three homogeneous fields per cell. A combined positional and angular check shares the same snapshot and skips Hessian restrictions during angular evaluation. The tests compare interval endpoints with the six-field path on a rational cylinder and an edited mixed chart.

Unchanged triangles retain their angular samples, analytic corners and bounds between passes. Splits and interior insertions keep unchanged rows in input order. A diagonal change invalidates the cache. A regression test compares every returned row against a fresh evaluation on the degree-six extrusion.

## Back-facing normals

For caps wider than a hemisphere, testing vertices alone is insufficient. With zero excluded, project the origin onto the cross-product box and normalize this closest point as an auxiliary axis. The projection inequality puts the whole box in its forward hemisphere. Add the angle between the two axes to the forward radius and clamp at π. This bounds a planar face at 135° to its reference within 10⁻¹¹ radians instead of returning π.

## Rotating before restriction to intervals

A degree-one panel on z = x + 2y with homogeneous row weights 1 and 1.2 lies in an oblique plane. Independent world-coordinate derivative intervals initially give a half-angle near 0.612 radians about its center normal. Repeating the check in a frame aligned with that normal before taking the hull reduces the bound to 5.2 × 10⁻¹³ radians. Both frames use the same local edits. Take the tighter of the two estimates.
