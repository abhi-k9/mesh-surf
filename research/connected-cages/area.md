# Surface area over rational cells

Integrate the Jacobian magnitude over native windows and retained UV triangles. The interval calculation bounds both tangents using restricted homogeneous Bézier nets and rational differentiation. For each parameter box, scale the derivatives by the corresponding UV spans. The resulting cross product has units of model area. For a trim, multiply by a bound on the triangle's fraction of that box. Midpoint intervals track true subtriangles across refinement.

## Directional subdivision

The two partitions trialed in `subdivision="directional"` each cover the same rectangle. Compare the sum of the two children's interval widths. Retain the better pair and charge the work for all four children. The default quarters policy keeps all four children of a single two-axis split.

| Case at absolute width 0.1 | Quarters | Directional |
| --- | ---: | ---: |
| Unit quarter cylinder with unit height | 5,461 | 253 |
| Quadratic bowl centered at (0.33, 0.67) | 857 | 969 |

Counts include all element evaluations at depth limit ten. The cylinder encloses π/2 in [1.54005, 1.60191] with either scheme. Both directions matter on the bowl. Directional subdivision need not be faster in that case.

## Extreme scales

A skew parallelogram with tangents (10¹⁵⁶, 0, 0) and (10¹⁵⁶, 10¹⁵⁰, 0) has area 10³⁰⁶. Multiplying the tangent scales first overflows. Separate binary mantissas and exponents for both tangent scales and both native spans. Combine the exponents only after measuring the scaled cross product. The tests also enclose a unit square with both parameter spans equal to 10¹⁷⁰ and to 10⁻¹⁷⁰.

## Triangular domains

Each trim trial joins a vertex to the midpoint of the opposite edge. The three resulting partitions each cover the original triangle. On the unit square with z = 2u(1 − u), the area integral is √5/2 + asinh(2)/4. A trim keeping the whole square reaches width 0.15 in 1,214 evaluations with directional bisection versus 2,474 with quarters. At width 0.02 the counts are 25,130 and 99,998 with depth limit 16. At a coarse width of 0.3 the rational quarter cylinder needs 1,286 evaluations versus 682. Quartering remains useful on less anisotropic inputs.
