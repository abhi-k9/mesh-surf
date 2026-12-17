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
