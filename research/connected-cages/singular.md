# When two spline surfaces have the same tangent plane

[Python example](../../README.md#locate-singular-intersections) · [Search](../../mesh_surf/_singular.py) · [Point solver](../../mesh_surf/_tangency.py) · [Shared areas](../../mesh_surf/_coincidence.py) · [Tests](../../tests/test_singular.py) · [Reproduce](singular.py)

Two regular sheets can meet with parallel normals at a single point, along crossing curves or over an entire area. At all three, the cross product of the normals vanishes. The usual [curve tracer](tracing.md) loses its direction. The separate `singular_intersections` query finds candidate junctions and shared areas on the same editable `SplineMesh` and `SplinePanel` objects.

![The bowl touches the plane at one point. The saddle crosses it along two lines. A rotated square covers seven eighths of a unit square.](singular.png)

The first two plots show signed height above the plane $z=0$. Put $x=u-0.39$ and $y=v-0.56$. The left graph has height $x^2+y^2$ and the middle graph has height $xy$. The gold points and the two dark tangent lines come from the query. In the right plot, the overlap polygon has eight paired vertices. Each pair supplies one parameter address on each sheet.

## Locate a contact

Patrikalakis, Maekawa and Cho discuss [collinear normals and finding components](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node109.html) and [directions at tangential intersections](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node123.html) in *Shape Interrogation for Computer Aided Design and Manufacturing*. A pair of parallel normals alone can also describe separated sheets. We require a common position in the same solve.

Write $X=X(u,v)$, $Y=Y(s,t)$ and $N=X_u\times X_v$. At regular parameter sites the five scalar equations in four unknowns are

$$
G(u,v,s,t)=(X-Y,\ N\cdot Y_s,\ N\cdot Y_t)=0.
$$

1. Reuse the [spatial search](intersections.md), including its exclusion of trivial self joins. Discard a box pair when **any** complementary minor of the position Jacobian stays strictly away from zero. The [component test](isolation.md) explains the derivative bounds. One such minor implies rank three everywhere, excluding parallel normals.
2. Check for a shared area before trying to locate a single point. Otherwise start at the box centers and use bounded Gauss–Newton steps with backtracking. The last two rows of the Jacobian use both sheets' analytic second partials. For example $N_u=X_{uu}\times X_v+X_u\times X_{uv}$. Unnormalized normals admit either orientation.
3. Divide positions by the largest model axis span $L$ of either box and scale each parameter step by $L$ divided by the corresponding partial length. A tiny residual can coexist with appreciable parameter error at a flat contact. Check the step size too before terminating early. Evaluate one-sided derivatives from inside each piece at a knot.
4. Keep a candidate only if both tangent frames have usable rank, the distance is at most `tolerance` and both the distance divided by $L$ and the sine between normals are at most $2048\,\epsilon$ for machine epsilon $\epsilon$. This is a numerical test. For example, a gap of $10^{-9}$ on a unit model fails even with `tolerance=0.001`.

## Distinguish a point from a junction

Align orientation and express the difference of the [shape operators](g2.md) in an orthonormal tangent frame $E$ at the contact, with unit normals $n,m$.

$$
D=E^T(S_X-\operatorname{sign}(n\cdot m)S_Y)E.
$$

A direction $d$ in this frame can follow a common curve only if $d^TDd=0$ to second order. The signature gives the following local possibilities.

| Eigenvalues | Point kind | Candidate tangent lines in model space |
| --- | --- | --- |
| Both positive or both negative | `isolated` | None. The signed gap has a strict local extremum. |
| $\lambda_- < 0 < \lambda_+$ | `branch` | Two. With world eigenvectors $e_\pm$, normalize $\sqrt{\lambda_+} e_- \pm \sqrt{-\lambda_-} e_+$. |
| One numerically zero | `tangent` | The single null direction. A higher-order isolated touch is still possible. |
| Both numerically zero | `tangent` | None established. Higher-order geometry controls the intersection. |

The numerical zero threshold scales with the larger operator entry and has a floor of $8\sqrt{\epsilon}/L$. Small or ill-conditioned features may remain undecided. Each line represents two possible travel directions. At boundaries, only some rays may enter both parameter domains. Distinct chart addresses and different one-sided classifications can represent the same physical contact.

## Check for other singular points

Finding one point can hide another in the same cell. Enclose the $5\times4$ Jacobian $J$ of $G$ throughout the product box, using the fixed scaling at the candidate. Rotate translated homogeneous coefficients into the common tangent frame **before** bounding them. This limits mixing between tangential variation and normal displacement on tilted models. Include active detail intervals, then apply the rational quotient rule.

Let $C$ and $H$ be the midpoint and radius of the interval matrix. For $R=C^\dagger$, a sufficient test, with extra numerical padding in code, is

$$
\left\|\,|I-RC|+|R|H\,\right\|_\infty < 0.99.
$$

Indeed, the Jacobian averaged along a straight segment in the box lies in the same interval. Multiplication by $R$ brings that average strictly within distance one of the identity. It therefore has full column rank. Integrating along the segment rules out two distinct zeros of $G$. This proves **at most one** in exact arithmetic. The numerical residual is the evidence for existence. The test says nothing about other transverse curves in the same box.

If uniqueness is undecided, retain the point and subdivide. A degenerate `tangent` sample leaves its box unresolved because a whole curve can satisfy the equations. Repeated hits with matching chart addresses, close parameters and equivalent lines are consolidated. A budget stop sets `truncated`. The remaining queue is omitted from `unresolved`.

## Recognize a shared area

A finite set of matching positions can be misleading. A quartic height $u(1-u)(u-1/2)^2$ vanishes at all four corners and the center, yet agrees with the plane only along three lines. The search uses three sufficient checks.

- **Identical copies.** Two independent objects with the same basis, parameter map, homogeneous controls and edits share every regular piece. Report each matching cell once, then use the self search to check other parameter sites. This avoids counting chart seams as extra point contacts. Passing the same object twice, or omitting the second, requests only the self search.
- **Affine maps.** Verify the affine representation at every coefficient of each constant-weight net. Map the first parameter square into the second by a least-squares inverse and clip the paired polygon to the second square. Require positive area on both sides. The maximum affine mismatch on a convex polygon occurs at a vertex. Add both nets' coefficient errors to bound the full deviation.
- **Rational rectangles.** Try the eight swaps and reversals of normalized coordinates. Compare full cells and also their common rectangle in whole-chart coordinates after independent refinement. Restrict the Bézier nets to that rectangle. For homogeneous maps $(A,w)$ and $(B,z)$, form the Bernstein coefficients of $(Az-Bw,wz)$. With positive product weights the maximum norm of the projected coefficients bounds $\|A/w-B/z\|$ throughout the rectangle. Binomial factors for the output degree cancel in each coefficient ratio.

For all accepted polygons, evaluate both sides at the vertices and check rank at an interior site. The boundary represents an affine map between UV polygons. Its edges in model space can be curved. A rational rectangle can leave its box pair unresolved when further matches outside the correspondence cannot be excluded. Regions are returned per piece, without merging adjacent polygons.

## Checks and cost

The [script](singular.py) applies eight random rotations with axis scaling and translation and eight further maps with a linear projective denominator. Each common transform preserves both known UV addresses. Differentiating the transform along the original saddle section gives independent reference directions. Testing both orders of the bowl and saddle against the transformed plane gives 64 queries. All resolved at the default depth.

| Maximum error over 64 queries | Measured value |
| --- | ---: |
| Euclidean UV error on either sheet | $1.90\times 10^{-15}$ |
| World position error | $1.54\times 10^{-15}$ |
| Sine between normals | $1.44\times 10^{-15}$ |
| Sine from an expected branch line to its nearest returned line | $1.02\times 10^{-15}$ |

With one OpenBLAS thread, Python 3.12.14 and NumPy 2.3.5, median times over seven calls were 4.9 ms for an isolated touch, 5.2 ms for a branch and 3.6 ms for the affine overlap. These examples each needed a single box pair. Ambiguous contacts can require many solves. Two separately constructed weighted G² cubes with the same moved edge handle returned 24 regions and no extra point contacts.

The [regression suite](../../tests/test_singular.py) also covers two singular points in a single cell, a self crossing with distinct chart addresses, a repeated knot, nonorthogonal lines, rational UV permutations, collapsed frames and a weighted vertex edit shared by four charts.

## Limits and next step

This is a floating-point search. The [shared frame](contact_precision.md) reduces sensitivity to translation. Input rounding, nearly parallel transverse crossings, small gaps, multiple roots and poor parameter conditioning can defeat it. A small residual at a higher-order contact can give a poor location. A collapsed parameter frame can prevent classification. General nonlinear reparameterizations and arbitrary compact edits are outside the region tests. For example, a flat plateau made by raising a local handle toward a plane leaves unresolved contacts.

Use `intersections` for proximity witnesses and `trace_intersections` for ordinary sections. Use the [intersection graph](graph.md) to start regular arcs along admissible rays, correct them against both sheets and follow paths across smooth seams. The graph checks both parameter addresses so that unrelated sheets crossing at one model position stay distinct.

## Reproduce

Run from the repository root with the package installed. Only the plot requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/singular.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/singular.py --figure research/connected-cages/singular.png
```
