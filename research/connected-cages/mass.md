# Mass properties on a cylindrical sheet

Run `PYTHONPATH=. python research/connected-cages/mass.py --audit` from the project root.

For a unit-radius quarter cylinder of height one and unit areal density, the area measure in angle and height is `dθ dz`. Its mass is `m = π/2` and its centroid is `(1/m, 1/m, 1/2)`. Integrating cosine squared, sine squared and their product gives central second moments `Qxx = Qyy = m/2 - 1/m`, `Qxy = 1/2 - 1/m` and `Qzz = m/12`. Both other mixed moments vanish by symmetry. Compare `trace(Q) I - Q` with the tensor of the faceted sheet.

| Requested chord tolerance | Triangles | Mass error | Centroid distance | Tensor error (Frobenius norm) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 0.15658 | 0.19321 | 0.09164 |
| 0.1 | 6 | 0.04006 | 0.04676 | 0.04629 |
| 0.01 | 56 | 0.00254 | 0.00295 | 0.00327 |
| 0.001 | 640 | 0.00016 | 0.00018 | 0.00021 |

Every error decreased in this example. Chord tolerance alone does not bound mass error on arbitrary geometry. The audit checks area, centroid and inertia discrepancies independently against numerical intervals from the rational spline.

For a triangular sheet the corner barycentric products integrate to the triangle area times 1/6 for squares or 1/12 for distinct corners. For a closed volume take oriented tetrahedra to the origin. The corresponding factors are 1/10 and 1/20 times signed volume. Both cases use integer coordinates on a common binary lattice per block. Sheet areas are first rounded to floating point. Volume determinants retain their exact integer numerators. The accumulator converts only the final mass, center and centroidal tensor to floating point.
