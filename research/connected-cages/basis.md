# Local control sensitivities

Use `surface.basis_derivatives(*site, side="++")` to obtain the scalar influence and five native partials for each control. At fixed weights, multiplying one row by the XYZ control increment gives its exact effect on position and all five partials. These linear contributions add across controls.

For a regular site `normal_jacobian(surface, *site)` maps each ID to a 3 × 3 matrix. Multiply on the right by an XYZ increment. The result is the first-order change in the unit normal. Differentiating orthogonality against both tangents gives the negative outer product of the surface gradient of influence with the current normal. Tangential motions have no first-order effect on this normal. A singular parametrization is rejected, even if the normal has a limit.

`weight_derivatives(surface, *site)` gives six XYZ response vectors per ID, differentiating with respect to the natural logarithm of the control weight. Its position component is the rational influence times (control position − surface point). Differentiate that product in each parameter for the remaining components. Dividing by the current weight gives the derivative with respect to weight itself. All these responses sum to zero because uniform scaling of the weights leaves the surface unchanged.

## Verification and timing

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/connected-cages/basis.py --audit`. It reconstructs each 3D derivative from scalar basis rows at 64 sites on each surface. It also checks the summed normal response to translation and summed log-weight response to rescaling. Four fixed sites include a crease, a triple knot and a nested vertex support. The other sites use a fixed random seed.

| Case | Largest reconstruction error | Normal translation residual | Weight scaling residual |
| --- | ---: | ---: | ---: |
| Locally refined panel | 2.1e-13 | 9.6e-16 | 2.0e-13 |
| Weighted cubic cube | 6.3e-14 | 2.6e-15 | 2.5e-14 |
| Regular cube | 9.9e-14 | 2.7e-15 | 6.3e-14 |
| G² cube | 9.5e-14 | 3.2e-15 | 4.7e-14 |

The initial scalar implementation took about 0.7 to 1.8 milliseconds per site on the development machine. The script reports elapsed times without a timing threshold. The per-site construction cost matters when many previews share a parameter address.
