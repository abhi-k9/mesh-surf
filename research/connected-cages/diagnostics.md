# Checking an edited surface for folds and focal distances

[API example](../../README.md#check-an-edit-for-folds-and-offset-limits) · [Region check](../../mesh_surf/_regions.py) · [Interval tests](../../mesh_surf/_bounds.py) · [Reproduction script](diagnostics.py) · [Regression tests](../../tests/test_diagnostics.py)

Two different failures matter for modeling. A small edit can reverse part of a surface between samples. A regular surface can also lose rank when displaced along its normal. `diagnostics` evaluates the local quantities at requested points. `check_region` bounds them over a complete connected chart or spline panel and reports boxes that need attention.

![Left, a reversed area in an edited plane. Right, two places on a weighted rounded cube where an offset has crossed a focal distance.](diagnostics.png)

**Left.** Insert seven handles at the same corner of a flat unit square. Move the last one in the positive x direction by twice its support radius, about 0.000122 model units. A 65 × 65 grid sees a positive projection everywhere it samples. The region check finds a negative projection at $(u,v)=(0.000030517578125,0)$. The map covers just one handle radius on each axis. On this planar example a sign change implies a zero of the area density between the two signs.

**Right.** A weighted unit cube uses the [G² construction](g2.md), with weights increasing from 0.7 to 1.3 in control order. The winding on chart zero points inward. The map shows the smaller of the two offset factors in the upper left of the chart. An offset of +0.1 passes the local check on the entire chart. At +0.2 both orange regions in this crop have crossed a curvature limit. The maps use dense samples for display. The region check operates on analytic derivative bounds independently of the plot.

## What the tests mean

For a parametrization $X$, let $J=[X_u,X_v]$. A regular site has two independent tangent directions. Its area density is $\lVert X_u\times X_v\rVert$. The condition ratio $\sigma_{\min}(J)/\sigma_{\max}(J)$ measures how anisotropic the parameter map is. It depends on parameter units. A thin but regular rectangle can have a small ratio. The implementation scales tangents before crossing and uses the same rank tolerance as the normal query. The special limiting normal at a cubic extraordinary vertex does not make that parameter frame regular.

For a fixed unit direction $r$, the signed area of the projection perpendicular to $r$ is $(X_u\times X_v)\cdot r$. A nonpositive value warns that the projection has become tangent or reversed. A curved regular surface can turn past a silhouette. Choose a direction appropriate to the part being checked. For interactive comparisons, `diagnostics` can instead take an array of normals saved at the same sites before the edit.

### Signed offset test

For $X_d=X+dN$ and shape operator $S=-\mathrm{D}N$ in the differential-geometric convention, the tangent map of the offset is $\mathrm{Id}-dS$. Its two factors are $1-d\kappa_i$. Positive curvature bends toward the oriented normal. The first focal distances in the negative and positive directions delimit an open interval containing zero. With $\kappa_1\le\kappa_2$ the lower limit is $1/\kappa_1$ if $\kappa_1<0$ and negative infinity otherwise. The upper limit is $1/\kappa_2$ if $\kappa_2>0$ and positive infinity otherwise.

* A cylinder of radius two with an outward normal reaches its axis at −2. An inward offset of −1.9 remains locally regular. At −2.1 the endpoint is regular again, but the path to it crossed a singularity.
* At the origin of $z=(x^2+y^2)/2$ both curvatures are +1. An offset of +1.25 has two negative factors. Their product is positive. Looking at the sign of the determinant alone misses both crossings.
* At the origin of $z=(x^2-y^2)/2$ the interval is $(-1,1)$.

The sample query distinguishes a zero factor at the requested distance from risk anywhere along the path. It uses a dimensionless tolerance of 128 machine epsilons on the factors. A singular site has undefined curvature and is marked at risk.

## How a whole box passes

1. Start with panel knot cells or the four half-cells of a connected chart. In a chart with local knots, incorporate each central LR correction into the corresponding restricted derivative nets after degree elevation. Split boxes at nested anchors down to the scale of the deepest active change. These boxes are temporary. Checking does not alter controls, cells or continuity.
2. Use the convex hull of each homogeneous Bernstein derivative net in a fixed local frame per box. Translating by a nearby point reduces interval inflation for rational weights. Rotating the axes toward the average tangent frame tightens the normal bounds. Any orthonormal frame works, so a collapsed average can use the original axes.
3. Enclose the remaining [detail terms](../../mesh_surf/_mesh_bounds.py). The nested displacements telescope into successive control differences times compact profiles. The univariate smooth profile decreases, its first derivative reaches −3 at 5/8 and its second derivative reaches −16 and +16 at 1/2 and 3/4. Endpoints and these extrema bound each interval. One-sided cubic crease profiles use endpoint extrema. At irregular corners, interval evaluation of the coordinate change and chain rule includes its first and second derivatives. In the central LR square the coordinate change is the identity.
4. Test regularity and orientation using interval arithmetic. If a nonzero offset is requested, also test positive definiteness as described below. When a bound is inconclusive, split all derivative nets directly at their midpoints. This avoids differencing nearly equal positions on tiny boxes.

Write the homogeneous position as $(H,w)$ with $X=H/w$. The weight must have a positive lower bound. For a chart direction $i$ set $A_i=H_i-Xw_i=wX_i$. The vector $C=A_u\times A_v$ has the same orientation as the ordinary tangent cross product. A box passes regularity if the interval for $C$ excludes zero by a numerical margin. A reference projection additionally needs a positive lower bound on $C\cdot r$.

For a signed offset distance $d$, let $G$ and $B$ be the first and second fundamental forms. A path from zero to $d$ avoids focal distances precisely when $G-dB$ is positive definite on a regular tangent frame. Orthogonalizing the frame gives the two principal factors above. The implementation bounds the entries of a scaled matrix

$$
w^2(G-dB)_{ij}=A_i\cdot A_j-dw\,N\cdot(H_{ij}-Xw_{ij}).
$$

The missing first derivative terms point along the tangent plane and vanish against the normal. Separate positive scalings of the parameter directions improve numerical range. The diagonal lower bounds must be positive, and their product must exceed the squared maximum absolute off-diagonal term with a roundoff margin. This avoids sorting interval eigenvalues and handles equal principal curvatures.

## Reading the result

The checker probes inconclusive boxes at their centers and corners, taking the one-sided derivatives from inside the box. A witness identifies a concrete site to inspect via `diagnostics`. Once an issue is witnessed the checker can stop splitting that box. A reported box can contain both good and bad points. The list is intended for finding problems, and does not trace every failure contour. Inconclusive boxes left at the depth or parameter precision limit are labeled `unresolved`. They block `clear` even if every sample happened to pass.

Use the [spatial search](intersections.md) to check actual spline geometry for self-contact and contact with another surface. A local check can miss a collision between distant sheets, overlap between separate charts, or a gap where two offsets meet at a crease. The bounds use floating-point arithmetic without directed rounding. Numerical uncertainty, particularly near singularities or at extreme scales, warrants independent checking. For an edited mesh use `control_charts(id)` to find charts to recheck. Include all affected charts when checking a join.

## Evidence and cost

The [audit](diagnostics.py) exercises cubic, quintic and G² rules on a cube, a triangle/quad pair and an open valence-five fan. It moves and reweights controls after activating vertex, edge, face, nested, crease and local knot edits. It checks the runtime homogeneous position and all five partials against their intervals on initial boxes and two subdivisions. All **122,472** sampled derivative sets passed with tolerance $2\times10^{-10}(1+|x|)$ per component. This is a consistency test against the evaluator. Independent analytic fixtures cover the sign convention, rank, both offset crossings and narrow reversals.

Representative warm medians on chart zero of the weighted G² cube above, over seven calls on Python 3.12 with NumPy 2.3.5 and one OpenBLAS thread, were

| Query | Boxes tested | Result | Time |
| --- | ---: | --- | ---: |
| 10,000 site diagnostics at +0.2 | — | Per-site arrays | 25 ms |
| Chart regularity | 20 | Clear | 6 ms |
| Chart offset +0.1 | 420 | Clear | 60 ms |
| Chart offset +0.2 | 2,576 | 27 witnessed offset issues and 488 unresolved boxes | 315 ms |

Pointwise feedback is useful during a drag. Whole-chart checks cost more near a limit. They have a default subdivision depth of six after splitting at the known knot and edit scales. Each subdivision replaces a box with four, so the worst-case work grows exponentially with the requested depth. No diagnostic tree persists after the query.

## Reproduce

From the repository root with the package installed, run the tests and the audit. Only the optional figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python research/connected-cages/diagnostics.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/diagnostics.py --figure research/connected-cages/diagnostics.png
```
