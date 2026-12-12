# Regular sectors at irregular vertices

For curvature continuity across edges, see the [follow-up G² construction](g2.md). It uses a different degree-nine rule from the early trial compared here.

The default bicubic rule gives zero first derivatives at an extraordinary vertex, even with a well-spaced cage. A limiting normal can hide very high curvature nearby. The [original experiment](README.md#curvature-test-and-a-trial-correction) moved a curvature peak into the interior of the cell.

The option `SplineMesh(..., corner_rule="regular")` gives each incident sector two usable tangents when the cage supplies a nondegenerate tangent plane. It uses one fixed **biquintic** net per affected corner, shared rational control IDs and the same local editing API. Smooth radial joins have geometric tangent continuity (G¹). Other base cells remain bicubic. The choice changes the initial shape. On the unit cube it moves the evaluated pole by 0.00617 model units. Existing calls retain the original cubic geometry.

[Usage](../../README.md#choose-an-irregular-corner-rule-and-measure-curvature) · [Construction](../../mesh_surf/_corner.py) · [Curvature query](../../mesh_surf/_curvature.py) · [Reproduction script](regular.py)

![Reflection stripes and principal curvature versus chord distance on a unit cube](regular.png)

The top row projects the three sectors at the same scale and reflects the same sinusoidal stripes from their analytic normals. The pinching in the cubic example is visible even though the normals match on the seams. The bottom row compares maximum absolute principal curvature at equal Euclidean distances from **each surface's own pole**. A bisection along each chart ray matches the distance because parameter speed differs substantially between the three rules. The degree-nine curve uses the earlier trial, which is available only in the research scripts.

| Chord distance along an edge ray | Cubic | Degree-nine trial | Regular quintic |
| ---: | ---: | ---: | ---: |
| 0.00001 | 9,061,766 | 3.36 | 4.00 |
| 0.0001 | 305,473 | 4.21 | 4.01 |
| 0.001 | 11,527 | 8.97 | 4.10 |
| 0.01 | 542 | 32.49 | 3.87 |
| 0.08 | 41.31 | 43.94 | 5.26 |

At the pole itself the regular rule gives two signed curvatures of approximately +3.9985 in inverse model units with the fixture's inward orientation. The largest value measured on a 101 × 101 grid on this sector was 13.56 at the outer boundary. A common tangent plane does not guarantee continuous curvature along a spoke, and the preserved outer rows limit how much of the surrounding shape can change.

## How the join works

Let $s,t$ increase into one oriented corner cell from its pole. Spoke $i$ is $t=0$ and spoke $i+1$ is $s=0$. At valence $n$ define $\theta=2\pi/n$ and $c=\cos\theta$. Across a spoke the adjacent nets share a quartic trace $R_i(s)$. Their two inward derivatives obey

$$
D_i^+(s)+D_i^-(s)=2c(1-s)^2 R_i'(s).
$$

The right side is parallel to the common tangent. Taking cross products with that tangent gives opposite inward orientations and matching oriented surface normals. A regular frame is required. This identity is linear in the extraction stencils. It therefore holds for arbitrary homogeneous control values, and the chain rule preserves it after rational projection. The factor vanishes with its derivative at the far end. A quartic trace derivative times a quadratic needs degree five. The last two rows along both outer edges stay equal to the degree-elevated original cubic rows. These choices match the outer first derivatives and leave four interior ordinates at their original elevated values.

### Pole, tangent and bending masks

Start with the oriented [D-patch stencils](README.md#surface-equation-and-coordinates) $Q^i$ of the cubic extraction. The following equations operate on control coefficients. Their constants are design choices for this implementation. They are fixed across geometries and are not a global fairness optimum.

- Set $P=Q^i_{00}$, $E_i=Q^i_{30}$, $L=\operatorname{mean}_i E_i-P$. Move the center to $C=P+0.06L$ to give the outer stencils some positive weight near the pole.
- Define the spoke tangents $T_i=1.35(Q^i_{20}-P)$. Their first harmonic gives $T_{i-1}+T_{i+1}=2cT_i$.
- For $n>4$ use $I_i=\sum_j \cos(2(i-j)\theta) E_j/n$. For valence three use zero because this mode aliases the tangent. Valence four uses the ordinary cubic rule.
- Set $K_i=0.55L+I_i$ and $B_i=0.55cL+(I_i+I_{i+1})/(2c)$. These correspond to one quadratic form sampled along successive spoke directions. In particular $B_{i-1}+B_i=2cK_i$.

The quartic trace control row is

$$
\left(C,\quad C+\frac{T_i}{4},\quad C+\frac{2T_i}{3}+\frac{K_i}{12},
\quad \frac{3Q^i_{20}+E_i}{4},\quad E_i\right).
$$

Thus $R_i'(0)=T_i$ and $R_i''(0)=2T_i+K_i$. Set the mixed derivative at the origin to $B_i$. The $2T_i$ term is tangential and cancels the derivative of the gluing factor there. The bending information is shared at the pole. An anisotropic saddle at valence three may need more shape information than this reduced mask provides.

For the two free entries of the inward derivative row at quintic indices 2 and 3, keep the original elevated cross derivative and add $c(1-s)^2R_i'$ in Bernstein form. Add the transverse correction

$$
a_j(T_{i+1}-cT_i)+b_j(B_i-cK_i),
\qquad a=(0.7+\tau,\,0.3+\tau/2),\quad b=(0.2,\,0.1).
$$

Use $i-1$ in place of $i+1$ and $B_{i-1}$ on the other side. The transverse terms cancel by the two harmonic identities. The tension $\tau$ is 1.2 for valence three and 0.6 otherwise. Both were selected empirically to control the transition. The constructor checks every resulting extraction coefficient for nonnegativity and each row sum for unity. It rejects a failed mask. This check protects the convex hull property independently of the sampling experiments.

## Keep local edits compatible

An unmodified smooth detail with zero cross derivative would generally violate the new gluing equation. Before evaluating it, apply the coordinate change

$$
\widehat s=s+c(1-s)^2(1-2t)_+^3\frac{st}{s+t},
\qquad\widehat t(s,t)=\widehat s(t,s).
$$

Here the positive part truncates at zero. The trace parameter is unchanged and $\partial_t\widehat s(s,0)=c(1-s)^2$. The smooth profile has zero inward derivative in its own coordinates. Each side therefore contributes half the required tilt. At the pole every active profile is constant or zero in a neighborhood, so the coordinate singularity of the auxiliary expression never enters the surface jet. Position, gradient and Hessian use the same map and the complete second-order chain rule.

The shift is bounded by $\max_{t\ge0} t(1-2t)_+^3=27/512$. Restricting to the corresponding 9/16-wide square in the half-cell provides conservative donor bounds. All smooth profiles share the map, preserving disjoint support interiors and the two-active-handle limit at a repeated site. In the central knot region both offsets vanish. A point outside cannot enter it because the smaller coordinate $m\le1/2$ can grow to at most $m+m(1-2m)^3\le1/2$. Thus LR segments retain their existing placement and transfer identity. Crease profiles keep their one-sided form. Their cubic Bernstein ordinates are elevated before the coefficient ratio test, including every nonzero inward row.

## Evidence and limits

**Whole-cell regularity on selected cages.** Project each homogeneous sector onto its pole tangent plane and let $X=(x,y,w)$ be the resulting weighted coordinates. The signed projected area density in half-cell coordinates is $\det(X_s,X_t,X)/w^3$. The script multiplies Bernstein polynomials directly and uses their minimum coefficient, with subdivision if needed, to bound the numerator over the entire square. Dividing a positive bound by the maximum weight cubed gives a lower bound on the area density. Continuous derivatives and strictly positive area on a compact sector imply finite one-sided curvatures throughout that sector.

For the unit cube, a reweighted cube and reweighted saddle fans of valences 3, 5, 6, 8, 12, 16, 32 and 64, the bound was positive on **194 of 194 sectors**. The smallest lower bound was 0.01098. The largest spread in signed pole curvatures between the incident charts at vertex zero was $1.58\times10^{-12}$. These bounds use floating-point arithmetic without directed rounding and apply to the tested base nets. They do not certify arbitrary edited geometry or exclude global self-intersection.

**Independent numerical checks.** The runtime forms the second fundamental form in an orthonormal tangent frame and solves a symmetric 2 × 2 eigenproblem. It scales the tangents separately and raises on a collapsed frame. The 70-digit calculation uses the mean and Gaussian curvature identities independently on the stored double-precision nets. The largest absolute difference was $5.33\times10^{-15}$ on a weighted cube and weighted valence-8 and valence-32 saddles, including the pole and coordinates as small as $10^{-30}$. The [tests](../../tests/test_spline_mesh.py) also cover a rational quarter cylinder, a bilinear saddle with skew coordinates, tangents across spokes, and finite differences of edited second partials.

**Joins and editing.** On the [six connected fixtures](README.md#evidence-on-connected-cages) the largest residual over 638 trace and gluing checks was $4.44\times10^{-16}$ in Bernstein first-difference units. The largest sampled normal component mismatch after moving and reweighting smooth handles was $5.69\times10^{-14}$. Activating all cube creases and six locally refined regions retained sampled rank 196/196. These checks supplement the [initial control-cage study](https://github.com/abhi-k9/mesh-surf/blob/aaa0fe837728b04afb15d237caf6f2272ba5ebe4/research/flat-cage-splines/README.md) with explicit tests of the geometric join, rational analytic shapes and simultaneous edits.

**Cost.** Affected cells store 36 base ordinates instead of 16. Computing 10,000 positions plus all five partials near a cube corner took about 12 ms with the new rule and 9 ms with the default in one warm comparison (Python 3.12, NumPy 2.3.5, one OpenBLAS thread, median of seven). With 12 nested handles the same run took about 21 ms for each. Timings vary by machine. No additional subdivision hierarchy or user controls are required by the new corner rule.

**Remaining risk.** Sharp edits can create arbitrarily large curvature or collapse the frame. G¹ joins can have different one-sided normal curvatures. The default remains cubic for compatibility. A useful next step for offsets is to measure and reduce cross-spoke curvature jumps while preserving positivity and the existing insertion transfer. A local Jacobian bound and a control hull alone cannot certify an offset against self-intersections.

## Reproduce

From the repository root with the package installed, run the following commands. The normal package dependency is NumPy. The optional high-precision comparison needs mpmath and regenerating the image needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python research/connected-cages/verify.py --rule cubic
OPENBLAS_NUM_THREADS=1 python research/connected-cages/verify.py --rule regular
OPENBLAS_NUM_THREADS=1 python research/connected-cages/regular.py
python research/connected-cages/regular.py --precision --figure research/connected-cages/regular.png
```
