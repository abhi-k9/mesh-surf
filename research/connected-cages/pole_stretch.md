# Length control near a cubic pole

Let u and v be the starting tangents and a and b their changes at the
proposed endpoint. Rational derivatives all share the positive denominator
W². Keep their polynomial numerators so every product below carries W⁴.
Write N = u × v and form two matrix fields

    B = u vᵀ − v uᵀ
    T = a vᵀ − b uᵀ.

For any vector x in the starting tangent plane, B(N × x) = |N|²x.
If D is the displacement derivative on that plane then T = DB. Thus
the norm of D is bounded by the spectral norm of T divided by |N|.

The product fields have a common Bernstein degree. For an axis z with
strictly positive projections on every live coefficient of N, the
largest coefficient ratio ||Tᵢ|| / (z · Nᵢ) bounds the quotient
everywhere the starting plane exists. At the collapsed corner both
tangents vanish. A repeated homogeneous 2 × 2 block in both fields makes
the constant, linear and pure second powers vanish in both products.
Omitting those five structural zeros keeps the estimate valid on every
approach. Small numerical coefficients cannot be discarded on that basis.

## Removing affine motion

For any fixed matrix L, the same argument applied to T − LB bounds
the residual ||D − L|| on the starting plane by a number r. We try a
uniform dilation and a least-squares fit, checking all residual coefficients
in both cases. The fit alone gives no guarantee. At time t the tangent map
differs from I + tL by at most tr. Each estimate is intersected with the
previous bounds. Fits can be discarded when the solver fails.

The implementation uses floating-point margins. A missing normal cone,
a profile crossing the box, or unresolved geometry can prevent a finite
answer. The caller must opt in to treatment of cubic poles.

## A rotation can temporarily shorten the surface

The editor follows straight control displacements. For a planar rotation
of angle θ, a unit length perpendicular to the rotation axis reaches
|cos(θ/2)| at the midpoint before recovering its starting length.
Checking the endpoints misses this compression.

For an affine velocity L, the metric of I + tL is quadratic in time.
Its three matrix Bernstein coefficients on a time span give a lower
bound from their smallest eigenvalues. We also use the endpoint chord
minus a bound on the interpolation error, h² ||L||² / 4 for span length h.
The maximum length occurs at an endpoint by convexity. Residual velocity
contributes at most the right endpoint time times r to the length error.

On a planar span the fit leaves one normal direction undetermined.
We extend the tangent image by an oriented normal with the geometric
mean of the two stretches. This recovers a rigid rotation or similarity
on a plane. The residual check still measures all three components.

## Directional distortion

Taking the largest length at one time and the smallest at another
overstates the shape change during a uniform dilation. We also bound
the spectral diameter of the affine metric using the same matrix
coefficients as the length test. The square of the ratio of the two
extreme singular values is one plus this diameter divided by the
smallest eigenvalue. On each time span we inflate that estimate by
the possible residual motion. A smaller child can reuse the parent's
upper bound. A nonpositive lower length cannot establish a finite
ratio by division.

At the same site and time the product of area ratio and anisotropy
equals the square of the larger principal stretch. The quotient gives
the square of the smaller one. The guard intersects these estimates
with the direct length bounds.

## Sampling close to a corner

In inward sector coordinates x and y, a collapsed bicubic has a first
partial with factors x and y² in separate terms. For very small nonzero
offsets, the evaluator divides this partial by x + y² and the other by
y + x². Ratios computed with √x and y avoid squaring a subnormal input.
The same positive factors apply to the reference cage and the motion,
so normal directions and relative tangential deformation are unchanged.
This path applies within a constant compact core or away from detail
windows. Native chart derivatives retain their original scale and may
round to zero. At the exact corner a motion query still requires
`allow_poles=True` to substitute the two leading spoke directions.

## Weighted triangle study

With the package installed, run these commands from the repository root.

```sh
python research/connected-cages/pole_stretch.py --audit
python research/connected-cages/pole_stretch.py --benchmark
```

The example joins one weighted quadrilateral to a triangle. Insert a
handle at the triangle center repeatedly and move the most recent one
in z by 10⁻⁵ × 16⁽¹⁻ⁿ⁾ for n insertions. Each support radius shrinks by
four. The corresponding local surface distance near the pole shrinks
quadratically. These are successively smaller edits.

For these cases the guard covers 48 profile rectangles and uses a
permitted stretch interval of [0.95, 1.05]. The interval-only column counts
unresolved leaves when `max_coefficient_boxes=0`. With polynomial
checks enabled all four drags clear. The bounds below are rounded.

| Insertions | Interval-only issues | Polynomial attempts | Lower stretch | Upper stretch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 12 | 0.95269321 | 1.04351760 |
| 2 | 20 | 20 | 0.98023023 | 1.01275154 |
| 5 | 24 | 24 | 0.96907722 | 1.04374920 |
| 8 | 24 | 24 | 0.96755366 | 1.04580195 |

The audit independently samples 32 interior sites in each leaf at
nine times. It factors the native starting Jacobian as QR and takes
singular values of the moving Jacobian times R⁻¹. This gives 55,296
site and time comparisons across the four cases. Separate tests include
axis and diagonal approaches, exact poles, and a motion whose intermediate
surface collapses. Sampling can reveal errors but cannot prove a global
bound. The enclosures themselves use floating-point arithmetic.

The benchmark times repeated checks of one unchanged preview with the
same starting nets, first disabling scalar bound reuse and then allowing
256 entries. It verifies equal reports. All 12 to 24 polynomial attempts
can be served by the cache on each repeat here. Changing the preview
discards those entries. Neither timings nor hit rates predict the cost
of a sequence of different control moves.
