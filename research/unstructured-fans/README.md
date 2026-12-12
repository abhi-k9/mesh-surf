# Exact insertion at an isolated extraordinary vertex

Follow-up work extends the construction to [connected cages, creases and local knots](../connected-cages/README.md) in `SplineMesh`.

This experiment uses the CAD design basis of Wei and colleagues on uniform, uncreased, isolated interior quad fans. One basis function corresponds to each original cage vertex. The output is a fixed collection of bicubic Bézier extraction matrices. A valence-three fan needs 12 polynomial cells for its three central faces. A valence-five fan needs 20 for its five faces. [Construction, §2.4.1, equations 4–22](https://arxiv.org/abs/2103.05726)

The script builds one exterior ring to supply regular neighbors, constructs the initial face/edge/vertex ordinates, splits each central face once, applies the nonnegative circulant D-patch smoothing matrix, and recomputes the shared ordinates. It operates on unit coordinate vectors, so the seam and partition checks apply to every control geometry for these two topologies.

Run `python research/unstructured-fans/probe.py` from the repository root. It checks:

- Nonnegative extraction coefficients and partition of unity on every extracted cell.
- Equality of the two cubic edge traces and oriented transverse derivative traces by comparing their Bernstein coefficients. Checks cover entire radial and internal edges.
- Zero first derivatives at the central parameter corner and a rank-two span of the leading spoke stencils. On the nonplanar fixture, sector normals obtained from these stencils agree to within 1e-12. An ordinary cross product of first derivatives at this corner would be zero.

## Is the space nested if we reapply the same masks?

Run `OPENBLAS_NUM_THREADS=1 python research/unstructured-fans/insertion.py`. Its first experiment takes the innermost subcell on every spoke, splits it exactly in half along both axes, and stacks all the resulting Bernstein coefficients into $B$. Let $A$ be the extraction from a new, smaller fan with the same topology and masks. A transfer for every old control geometry would solve $AX=B$. We give the fit the freedom to move **all** the finer controls, including its outer ring. The least-squares relative Frobenius residuals were as follows.

| Valence | Reapplied construction | Relative residual |
|---|---|---:|
| 3 | Positive D-patch masks | 0.015491 |
| 4 | Regular bicubic, no extraordinary projection | 1.65e-15 |
| 5 | Positive D-patch masks | 0.017805 |

The regular case provides a control for the orientation and subdivision code. The other two results rule out this particular strategy in the tested charts to numerical precision. These are errors in basis coefficients. A particular cage can have a much smaller geometric error. The paper refers to distinct refinement procedures for different spaces. This experiment concerns reapplying the same design extraction under dilation. [Wei et al., §2.6](https://arxiv.org/abs/2103.05726)

## A local insertion rule with bounded overlap

The second experiment keeps the original functions in the span of the new basis by construction. It adds one scalar degree of freedom per coordinate at the extraordinary point. The rule below is a project experiment built on positive extraction, cubic knot subdivision and partition of unity.

![The first added function becomes an annulus on a five-sector chart. Along a spoke, six successively inserted functions have only pairwise overlap.](influence.png)

**1. Choose the influence.** Write $(s,t)$ for normalized coordinates of an innermost subcell, measured from the extraordinary corner. On the central subcell of each sector take $\phi(s,t)=h(s)h(t)$ and set it to zero elsewhere. The function $h$ has four equal cubic Bernstein intervals with coefficient rows

$$
(1,1,1,1),\quad(1,1,1,5/6),\quad(5/6,2/3,1/3,1/6),\quad(1/6,0,0,0).
$$

It equals one on the first quarter, drops monotonically to zero and has two continuous derivatives. At either end the first and second derivatives vanish. Thus the profile agrees across the spokes, its transverse derivative there vanishes, and extension by zero preserves both derivatives at the outer edge. In particular the original singularity in the chart coordinates at the center stays in place. In a polynomial model a displacement of this handle translates the central plateau and preserves the leading tangent stencils there.

**2. Take a share of each old basis function.** Subdivide the old central subcells into $4\times4$ rectangles. Write $a_{ji}$ for the Bernstein coefficients of $N_i$ and $b_j$ for those of $\phi$ on this common partition. With $j$ ranging over the whole fan, set

$$
d_i=0.8\min_{j:b_j>0}\frac{a_{ji}}{b_j},\qquad
g=\sum_i d_i,\qquad
N_i'=N_i-d_i\phi,\qquad N_*'=g\phi.
$$

The safety factor 0.8 leaves a margin in the coefficient inequalities. A positive $g$ is essential and is checked. All coefficients remain nonnegative. The sum of the functions stays one. Keep the old controls $H_i$ and initialize the added homogeneous control to $H_*=\sum_i d_i H_i/g$. Substitution cancels the subtracted terms exactly. With positive weights this also preserves the Cartesian surface and keeps the new weight positive. The new function introduces internal polynomial breaks within a previously single polynomial cell. Hence it lies outside the old span. The enlarged basis spans the old space and adds exactly one independent function.

**3. Repeat inside the plateau.** Set $\phi_k(s,t)=\phi(4^ks,4^kt)$ using zero extension. The next support fits exactly inside the previous plateau. Replace the last central basis function $g\phi_k$ by $g(\phi_k-\phi_{k+1})$ and $g\phi_{k+1}$, giving both the current central control. This is exact even after that control has moved. The first function becomes annular. Earlier annuli vanish throughout the new central square. At most **two added functions** overlap on an open cell, regardless of insertion count. Their coefficients can be stored on a flat cell partition. The original fan still contributes its valence-dependent controls.

### Results for six successive insertions

| Valence | Initial → final independent controls | Central gain $g$ | Peak added functions per cell |
|---|---:|---:|---:|
| 3 | 19 → 25 | 0.679 | 2 |
| 5 | 31 → 37 | 0.586 | 2 |
| 6 | 37 → 43 | 0.578 | 2 |
| 8 | 49 → 55 | 0.554 | 2 |

At every step the script checks full numerical column rank over the fan, nonnegativity, partition of unity, matching C¹ spoke coefficients, C² across the new interior cuts, compatibility with adjacent unmodified cells, and the coefficient transfer identity. The largest absolute transfer error was $2.22\times10^{-16}$. The gain is the central polynomial basis value. Rational influence also depends on the weights. To regenerate the image add `--figure research/unstructured-fans/influence.png` with Matplotlib installed.

### Scope and cost

Each insertion replaces one cell per sector by 16, adding $15n$ cells at valence $n$. The support radius shrinks by four in the chart. The dense arrays in the probe serve rank and transfer checks. A runtime implementation would store only active columns per cell. The overlap bound concerns the new handles, with no universal 16-control bound on irregular cells.

The construction gives a central detail handle. General off-center insertion and selectable spoke creases require separate constructions. Strong displacements at small radii can produce high curvature or folds. A production extension still needs shared extraction with neighboring irregular faces, tests of boundary and crease termination, stable characteristic normals for rational data, and comparisons of curvature and reflection lines under real edits. The public `SplinePanel` currently uses the rectangular LR chart.
