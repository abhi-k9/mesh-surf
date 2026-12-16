# Local control sensitivities

Use `surface.basis_derivatives(*site, side="++")` to obtain the scalar influence and five native partials for each control. At fixed weights, multiplying one row by the XYZ control increment gives its exact effect on position and all five partials. These linear contributions add across controls.

For a regular site `normal_jacobian(surface, *site)` maps each ID to a 3 × 3 matrix. Multiply on the right by an XYZ increment. The result is the first-order change in the unit normal. Differentiating orthogonality against both tangents gives the negative outer product of the surface gradient of influence with the current normal. Tangential motions have no first-order effect on this normal. A singular parametrization is rejected, even if the normal has a limit.

`weight_derivatives(surface, *site)` gives six XYZ response vectors per ID, differentiating with respect to the natural logarithm of the control weight. Its position component is the rational influence times (control position − surface point). Differentiate that product in each parameter for the remaining components. Dividing by the current weight gives the derivative with respect to weight itself. All these responses sum to zero because uniform scaling of the weights leaves the surface unchanged.
