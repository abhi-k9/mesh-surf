# Centered integration

Run `python research/connected-cages/integration.py --audit` from the repository root with `PYTHONPATH=.`. The reference areas are 3/2 for a trapezoid and π/2 for a unit quarter cylinder.

For `J = ||N||`, `N = Su × Sv`, a regular element has
`Ju = (N / J) · (Suu × Sv + Su × Suv)` and similarly for v. Bound each gradient component with restricted rational derivatives. Subtract the midpoint of each gradient interval from the integrand's derivative. The resulting change to the mean about the UV centroid is zero because the subtracted linear function has zero mean. Integrating the remainder along segments from that centroid bounds the error by the sum of gradient half-widths times mean absolute coordinate deviations. These deviations equal span/4 on rectangles and are at most span/√18 on triangles by the barycentric variance formula. A separate term covers rounding of the sample location. Both tangent scales stay constant throughout the estimate.

| Domain and subdivision | Target width | Range checks | Centered checks |
| --- | ---: | ---: | ---: |
| Quarter cylinder, directional | 0.01 | 2045 | 125 |
| Full trim, quarters | 0.1 | 10922 | 170 |

On the untrimmed cylinder with quarter splits, successive depths 2 through 5 gave widths 0.34529, 0.07876, 0.01902 and 0.00469. This is consistent with second-order decay as the cell diameter halves. A check in centered mode includes computing second partials and sampling. Counts measure work in elements and cannot predict wall time directly.

The method intersects two numerical enclosures. Cells crossing a knot or admitting zero area density retain the original range. Near those cells convergence can be slower. Floating-point interval arithmetic uses numerical margins. The study checks known integrals and does not establish directed-rounding guarantees.

## Surface centroid

Use the same UV mean site c and bound the displacement `D = P - P(c)`. For a lower density bound a, `E[JD] = a E[D] + E[(J-a)D]`. The first term uses the derivative-width estimate on position. The second uses the density range times a bound on mean absolute displacement. Divide their combined bound by the lower mean density and intersect with the full displacement range. When the density can vanish, retain the latter. This recovers the centroid of an affine planar triangle or rectangle to numerical precision on its initial cell.

Weights affect both numerator and denominator of the centroid. At a trial coordinate t the smallest possible residual `sum(w (x-t))` uses the largest allowed area below t and the smallest above t. Solving for a zero preserves that dependence. A final residual divided by a conservative total-area endpoint keeps the enclosure valid even if iteration stops early. Negating x gives the upper endpoint.

## Local covariance

The area-weighted covariance of each element contributes to its inertia in addition to the displacement of its own centroid. For a linear map L about the UV mean, uniform second moments are the sum of outer products of the two mapped rectangle span vectors divided by 12. On a triangle use the three mapped vertex deviations with the same divisor. The derivative intervals bound the difference between the actual displacement and L. A separate error term bounds reweighting by the varying area density and subtracting the weighted mean. Intersect this estimate with the unconditional displacement bound.

The integration batch evaluates positions and first partials together at the mean sites. All cell intersections index the same samples. This avoids a repeated position evaluation for each centroid or inertia batch. The default range-only area path needs no samples.

## A mixed cage after a local edit

The audit also integrates a weighted triangle and quad over their seven connected charts. It first checks that adding a crease handle preserves the original moments. Then it changes the handle's height and weight, and uses independent tensor-product Gauss–Legendre rules of orders 16 and 24 per quadrant. The two numerical references agree within the audit tolerances. The higher-order estimate falls inside each interval. At a width target of 0.05 the area, centroid and inertia searches checked 1224, 488 and 1000 elements respectively. Each quantity uses its own physical units.

Inertia aggregation scales area and position by separate powers of two. Covariances scale with the square of the position factor. Restore both scale factors together with density after summation. Otherwise the intermediate product of area and covariance may underflow or overflow even when the physical result fits. This still requires representable local derivatives, areas and covariances. Extreme scale differences may leave the result unresolved.
