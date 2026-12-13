# Bounding spline normal error

For each oriented stored facet, restrict the homogeneous Bézier fields to the intersection of its UV bounding rectangle with each active knot cell. Rational differentiation gives component intervals for both tangents, including compact mesh edits. Positive rescaling before the cross product limits dependence on native axis units. Expand the resulting box for roundoff. If it contains zero, the regularity test is inconclusive and the upper angle is infinite.

Against the stored unit facet normal, the tangent cross product has a lower axial projection and an upper transverse length. In the forward half-space their atan2 gives an upper angle. Outside it π is always safe for a regular field. Take the maximum over all cells and the seven measured sites. The method is numerical and does not implement directed rounding.

The [degree-six extrusion](angles.md#a-missed-angular-peak) passes a seven-site check at 0.001 radians. The new test rejects the initial triangles, refines, and checks the result against independent polynomial slopes at 43 locations per triangle. It also checks a crease whose two constant normal fields must stay separate.
