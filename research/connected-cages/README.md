# One positive basis on connected cages

The results below describe the default cubic rule. The [quintic study](regular.md) introduces regular tangents. The [G² study](g2.md) adds curvature continuity across smooth joins, with a [comparison on a weighted saddle](g2.png). The [diagnostics study](diagnostics.md) checks edited charts for loss of regularity, projection reversals and local offset limits. The [intersection study](intersections.md) examines contacts within a single cell and between distant parts of edited surfaces. The [tracing study](tracing.md) follows these contacts across chart boundaries and tests curve accuracy. The [component study](isolation.md) looks for multiple curves and hidden loops inside the same pair of cells. The [tangency study](singular.md) locates isolated contacts, estimates branch directions and detects shared areas. The [intersection graph study](graph.md) connects arcs at those junctions and follows the paths across charts. The [region study](regions.md) extracts oriented boundaries and holes from the intersection graph. The [trimming study](trim.md) restricts the spline to selected regions and measures tessellation error across the retained domain. The [synchronization study](sync.md) pairs two trim boundaries, measures gaps between samples and checks a capped surface. The [shell study](shell.md) checks orientation, free edges and vertex fans, then measures mesh volume against analytic references. The [interference study](interference.md) tests the resulting triangles for crossings, touches and coplanar overlaps, including pairs that share a vertex or edge. The [solid study](solid.md) finds nested boundaries, orients cavities and measures net material volume. The [point query study](queries.md) checks signed distances and measures how accurately a nearest triangle locates a point on the source spline. The [projection study](projection.md) refines that address on the trimmed spline and tests competing minima, creases and polygonal cuts. The [bounded projection study](bounded.md) searches all retained cells and measures the remaining distance gap under explicit work limits. The [precision study](precision.md) separates input rounding, distance accuracy and world-coordinate rounding for small features far from the origin. The [contact precision study](contact_precision.md) applies local coordinates to both surfaces and checks clearance decisions, curve topology and the accuracy of shared vertices. The [tessellation precision study](tessellation_precision.md) compares local spline values with stored triangles and measures errors between probes. The [tessellation bounds study](tessellation_bounds.md) derives conservative checks over retained triangles and tests them against continuous extrema. The [seam bounds study](seam_bounds.md) checks both trace separation and deviation from the stored straight edges. The [Bernstein restriction study](restrictions.md) measures the cost of these checks on trimmed panels and edited cages.

The [cell grouping study](cell_groups.md) checks derivative bounds across many knot rectangles. The [chart evaluation study](chart_batches.md) measures the cost of repeated samples and how local edits affect reuse. The [frame study](frames.md) compares first-order evaluation and verifies analytic normals at creases and on a closed solid.

The [crease study](creases.md) checks that tessellation follows finite C⁰ intervals and retains holes. The [angular study](angles.md) compares facet normals with spline normals, tests paired refinement and identifies [a peak missed between samples](angles.md#a-missed-angular-peak).

The [normal bounds study](normal_bounds.md) covers continuous angular checks on trimmed triangles and native windows. The [area study](area.md) compares parameter integration with the area of the stored facets. See [centered integration](integration.md) for derivative bounds, mixed-cage checks and covariance, and [mass properties](mass.md) for the curved sheet convergence study.

**Recommendation.** Use `SplineMesh` for exploring control layouts, influence, creases and local refinement across irregular topology. The [chart edit study](chart_edits.md) tests reversible knot editing in the central half of each chart. Use `SplinePanel` for a tensor-product start with reversible knot editing across the full domain. Both use rational basis functions and the same local knot splitting code. The main obstacle to curvature-sensitive CAD is the shape near extraordinary vertices. The [curvature experiment](#curvature-test-and-a-trial-correction) below shows why even very good normal agreement is insufficient.

[Python examples](../../README.md#edit-a-connected-spline-cage) · [Source](../../mesh_surf/spline_mesh.py) · [Previous isolated fan experiment](../unstructured-fans/README.md) · [Panel audit](../kernel-audit/README.md)

## What changed after the literature review

| Source | Useful result | Choice here |
| --- | --- | --- |
| Wei et al., [Analysis-suitable unstructured T-splines, multiple extraordinary points per face](https://arxiv.org/abs/2103.05726), §2.4.1, equations 4–22 | A positive design basis can smooth disjoint extraordinary corners on the same face after a single split. The analysis and design spaces have different goals. | Use the design masks and the nonnegative projection with $\beta=0.4$. Extend them to shared cage IDs, open edges and one-time triangle conversion. Recheck joins and positivity for the extensions. |
| Nguyen & Peters, [Refinable C¹ spline elements for irregular quad layout](https://pmc.ncbi.nlm.nih.gov/articles/PMC4834718/) | Nested refinement and a singular parametrization can coexist. Projected bicubics with double knots can connect to polynomial splines over hierarchical T-meshes. | Preserve an explicit transfer identity for each added handle. Evaluate just the two nonzero added terms for nested center edits. No recursive subdivision during evaluation. |
| Takacs & Toshniwal, [Almost-C¹ biquadratics](https://arxiv.org/abs/2201.11491) | Accommodating general boundary vertices and retaining smoothness on whole edges are distinct goals. Edges incident on extraordinary vertices can have only C⁰ continuity even with C¹ vertex data. | Test the entire polynomial trace and the cross derivative of every smooth join. Restrict the supported open boundary fans until a wider rule passes those checks. |
| Gupta, Karčiauskas & Peters, [Boundaries and creases for spline surfaces with extraordinary vertices](https://doi.org/10.1016/j.cad.2026.104111), [author manuscript](https://www.cise.ufl.edu/research/SurfLab/papers/26BdyCrease.pdf), §§3–6 | Virtual control net extensions reuse smooth surface rules for boundary and crease treatment. Reflection such as $2q-p$ can introduce negative stencil entries. | Use positive boundary curves and a compact one-sided crease profile. This gives one new crease handle per input edge. It limits control of the ends and of intersecting folds. |
| Karčiauskas & Peters, [Fast bi-3 Quadratic-Attraction Subdivision](https://www.cise.ufl.edu/research/SurfLab/papers/25p5bi3.pdf) | Quadratic attraction targets bounded curvature and improved surface quality. | Treat curvature along spokes and diagonals as a separate acceptance test. Explore a finite polynomial correction with the existing control IDs. |

The connected construction below combines ideas from these sources with a separate local insertion rule. Claims about analysis suitability, global linear independence, curvature bounds and convergence of the published methods do not automatically carry over.

## Surface equation and coordinates

A sample $x$ is a point of a mesh of unit squares with matching edges identified. A chart ID and two coordinates address that point. For control position $P_i$ and weight $w_i>0$, use $H_i=(w_iP_i,w_i)$ and

$$
H(x)=\sum_i N_i(x)H_i,\qquad
S(x)=\frac{H_{xyz}(x)}{H_w(x)},\qquad
R_i(x)=\frac{N_i(x)w_i}{H_w(x)} .
$$

A single original vertex can contribute in several charts. Each extracted bicubic cell stores the sparse matrix mapping the shared control IDs to its 16 homogeneous Bézier ordinates. Positions, analytic partials and normals use those matrices. Moving $P_i$ by $\Delta$ with weights fixed changes the evaluated point by $R_i(x)\Delta$. With nonnegative functions summing to one, the local Euclidean control hull encloses the surface. A plane missing this hull misses the chart. This suffices for conservative rejection and supplies no intersection count or injectivity guarantee.

1. **Build the atlas.** For all quads, take one chart per face. With any triangles, form one chart per corner of every face by inserting the homogeneous edge and face averages in the extraction stencils. These virtual points never become editable controls. Even a remote quad uses corner charts in that case. Adding a triangle to the input and reconstructing the atlas can therefore change the initial shape elsewhere. Subsequent handle insertions preserve the fixed atlas.
2. **Extract cubic coefficients.** Assign the four interior ordinates with weights $(4,2,1,2)/9$ starting at each corner. Average opposite interior ordinates along a shared edge and average around the vertex. At an open edge use the two endpoint blends $(2,1)/3$ and $(1,2)/3$. Pin a one-face boundary corner and average the two incident boundary ordinates at a two-face boundary vertex. Reject larger boundary fans. In particular, some reentrant boundaries fall outside this scheme.
3. **Handle irregular vertices.** Split each chart into four equal squares. Apply the circulant D-patch projection once per irregular interior fan. Recompute the shared ordinates in affected charts, preserving the outer boundary. A direct tensor restriction suffices elsewhere. On a fully regular uniform interior this agrees with a bicubic B-spline span after converting derivative units. Open boundary curves and mixed charts use the rules above.
4. **Orient the jets.** After matching the direction of the edge parameter, the trace rows satisfy $A_0=B_0$ and the inward rows satisfy $A_1+B_1=2A_0$. This enforces equal positions and equal first derivatives in consistently oriented unit coordinates. First derivatives vanish at a singular D-patch corner. There, use the oriented pure second partials for a limiting normal if the frame has rank two. Identical corner ordinates are stored bitwise equal to suppress spurious first derivatives. A collapsed frame has no defined normal.

## Add local controls without an active stack of levels

Use a compact cubic $h$ in each direction. For normalized distance in $[0,1]$, the four equal subintervals have the following Bernstein coefficients. Extend by zero beyond 1.

$$
\begin{pmatrix}
1&1&1&1\\
1&1&1&5/6\\
5/6&2/3&1/3&1/6\\
1/6&0&0&0
\end{pmatrix}
$$

A smooth insertion uses $\phi=h(s)h(t)$, with distances scaled to a radius of one quarter of a chart. A vertex, edge midpoint or face center shares this profile across all incident cells. The plateau and zero extension match through second order. Let $m_i$ be the minimum restricted Bernstein coefficient of $N_i$ over all incident support squares, taking missing entries as zero. Set $d_i=m_i/2$, $g=\sum_i d_i$ and require $g>0$. Replace $N_i$ by $N_i-d_i\phi$, add $g\phi$, and initialize its control to $\bar H=\sum_i d_iH_i/g$. The update is

$$
H_{\mathrm{new}}(x)=H_{\mathrm{old}}(x)+g\phi(x)(H_*-\bar H).
$$

At insertion $H_*=\bar H$, so this preserves the complete rational surface and all defined derivatives. After an edit the original controls remain independent handles. The implementation recomputes $\bar H$ from the current controls. The new control keeps its own homogeneous value.

**Repeated insertion.** With $\phi_k=h(4^k s)h(4^k t)$, split $g\phi_k$ into $g(\phi_k-\phi_{k+1})$ and $g\phi_{k+1}$, copying the current control. The inner support lies wholly within the previous plateau. Only two new functions at that site can contribute at one sample, including after edits. The exponent of $\max(s,t)$ selects the pair directly. A point at zero uses the last handle. Storage grows by one control per insertion, the base cell count stays fixed, and parameter precision limits the smallest radius. A large displacement at a small radius can create a fold.

**Creases.** Take $h(s)$ along the original edge from midpoint to endpoint and $(1-t)^3$ inward over a half-chart. Both sides share the same trace. Their inward derivatives allow a normal jump when the shared handle moves. The fold tapers towards each endpoint. At any point in a half-cell at most two such profiles and one smooth site overlap. For a crease, compare each positive profile ordinate against the corresponding base ordinate after subdivision and take 20% of the minimum ratio per control. Each crease consumes at most 20% of each base function and the smooth site at most 50%, leaving at least 10%. This argument also covers the nested partition of a smooth site. A positive remaining weight sum and a partition of unity follow.

Removing a crease deletes the term with $\delta=g(H_*-\bar H)$. Let $r$ bound the norms of all local control positions in the evaluation frame and $w_{\min}$ be the minimum active weight. The rational displacement is bounded by $(\|\delta_{xyz}\|+r|\delta_w|)/w_{\min}$ since $0\le\phi\le1$. An untouched crease can disappear exactly. After a handle or donor has moved, the bound may be conservative. It bounds positions only.

## Transfer to local knot segments

On $[1/4,3/4]$, take the open cubic knot vector with eight equal spans. The center profile $h(4|u-1/2|)$ equals the sum of the five interior B-splines, indices 3 to 7 counted from zero. Tensoring gives 25 functions and a C² zero extension. The [coefficient check](verify.py) compares all 1,024 Bernstein ordinates on 64 cells. The maximum residual is $1.11\times10^{-16}$.

Give every one of these 25 controls the previous central value. Splitting scaled homogeneous coefficients by the LR knot insertion rule then preserves an already moved or reweighted center. An edit returns created and retired IDs. The example short segment creates 26 controls on first use. Subsequent refinements use the same flat layout. A complete auxiliary tensor layout validates segment endpoints, multiplicities and support, with public IDs only on participating basis rows. A cell admits up to 16 active LR terms in addition to the base and crease terms.

The first activation has a real cost even when the requested line already belongs to the initial knot vector. The compact support keeps edits inside one chart and leaves the seam jets unchanged. Knot selection controls the detail's smoothness and cannot raise the smoothness of an underlying join. Chart-local knot removal and conversion after several nested insertions at that same center remain open. There is no general off-center insertion across a chart seam.

## Evidence on connected cages

`verify.py` first checks nonnegative extraction, partition of unity, numerical column rank and both seam identities on every interior half-cell join. Then it inserts and moves smooth handles at every vertex, face and edge, varies rational weights and compares normals at 33 points per chart edge. Finally it moves every interior crease, checks positional agreement, reconstructs sampled points from the exposed influence weights and measures rank on 90 seeded samples per chart. The final ranks cover these simultaneous edits. The separate LR transfer check and [unit tests](../../tests/test_spline_mesh.py) cover segment editing.

| Cage | Joins | Largest trace or first-difference residual | Largest smooth normal component mismatch | Sampled rank / controls |
| --- | ---: | ---: | ---: | ---: |
| Cube | 48 | 1.11e−16 | 6.55e−15 | 46 / 46 |
| Tetrahedron | 96 | 2.22e−16 | 1.32e−14 | 24 / 24 |
| Quad and triangle | 46 | 4.44e−16 | 1.60e−14 | 19 / 19 |
| Open fan, valence 3 | 84 | 2.22e−16 | 1.50e−15 | 98 / 98 |
| Open fan, valence 5 | 140 | 2.22e−16 | 2.19e−15 | 162 / 162 |
| Open fan, valence 8 | 224 | 2.22e−16 | 3.39e−15 | 258 / 258 |

As a further stress test the script transfers all six cube face handles to independent LR layouts, inserts one short segment per face, and perturbs every new position and weight. It retains all the original cage vertices, smooth vertex and edge handles and creases. With 90 additional samples inside each local knot region, the 1,080 by 196 influence matrix has numerical rank **196**.

The 638 coefficient comparisons cover entire joins for the listed base topologies, independent of geometry. The tests after moving handles sample particular geometries. Full rank on these examples is encouraging. A proof of independence for all cages and combined LR edits is still missing.

### Cost of repeated insertion

Warm medians for 10,000 positions plus all five partials near one cube corner, seven repetitions, Python 3.12.14, NumPy 2.3.5, single OpenBLAS thread. Each new handle was moved before timing. This measures a batch in one chart, excluding construction and edits.

| Handles added at the vertex | Peak added handles sampled | Stored base cells | Time per batch |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 24 | 6.38 ms |
| 1 | 1 | 24 | 11.18 ms |
| 6 | 2 | 24 | 12.33 ms |
| 12 | 2 | 24 | 11.68 ms |

These times depend on the machine. A high-valence vertex still has more original neighbors. An LR edit builds a separate local layout and a batch crossing many knot spans incurs grouping and extraction costs. The constant overlap result applies to repeated centered insertion. No universal 16-control bound holds for the entire mixed basis.

The implementation assembles sparse stencils until the last per-cell extraction, reprocesses only charts incident on irregular vertices, caches homogeneous derivative nets by support and evaluates paired samples using tensor weights and a matrix product. Editing an original control invalidates only incident base nets. Details are applied against the current donor blend.

## Curvature test and a trial correction

![Maximum absolute principal curvature on a rounded unit cube, along an edge and a diagonal](curvature.png)

The log plots use the local coordinate $s$ in a corner half-cell and distinct vertical ranges. At $(s,t)=(0.002,0)$ the bicubic unit-cube example has maximum absolute principal curvature $2.583\times 10^8$ in inverse model units. At $(0.002,0.002)$ it is about 1,100. The normal can converge even as curvature diverges. Along a spoke one tangent decays quadratically in the distance parameter. Dividing by the squared area of the tangent parallelogram in the curvature formula magnifies higher-order shape errors and floating-point noise.

[`curvature.py`](curvature.py) tests a different local polynomial using the same IDs. This experiment changes the original shape. It does not run inside `SplineMesh`. Let $C$ be the central stencil, $A=Q_{20}-C$, $B=Q_{02}-C$ from the oriented corner net, $P$ the original vertex stencil and $c=\cos(2\pi/n)$ at valence $n$. Use

$$
X=s^2-\tfrac14 s^3-1.2cs^2t+1.2st^2,\quad Y=X(t,s),\quad
\rho^2=X^2+2cXY+Y^2,
$$

$$
T=C+3(XA+YB)+\tfrac12(1+c)\rho^2(C-P).
$$

The cross terms keep the leading transverse behavior of the projected spoke. The radial term adds quadratic bending in the two characteristic coordinates. The constants governing the cubic decay and bend are trial choices. Elevate the original cell to degree nine in each variable. Use the ordinates of $T$ for $i,j\le6$ and $i+j\le7$, preserving the last three rows on each outer edge. Both sides of each spoke change their trace and inward row together. The script checks those identities, nonnegativity and partition on the cube and open fans of valence 3, 5, 6, 7, 8, 12, 16, 32 and 64. Maximum spoke coefficient residual was $2.22\times10^{-16}$.

At the same two cube samples the measured values fall to 3.16 and 3.10. Yet the edge profile peaks at 50.66 near $s=0.419$, and the diagonal peaks at 8.29 near $s=0.199$. Direct double-precision fundamental forms become unreliable very near the singularity. The plots stop at $s=0.002$ and describe only these directions. This is insufficient evidence for a bounded-curvature guarantee. The trial also costs 100 ordinates per affected cell and needs new positivity checks for detail insertion.

**Next design decision.** Retain the bicubic evaluator for editing and work on a better irregular-corner rule before offsetting or machining. Compare a regular characteristic reparametrization and curvature-constrained transition rows on the same physical distances, include anisotropic saddles and high valences, and use high-precision checks near the pole. Require uniform bounds across directions, reflection-line quality and positive transfer after refinement before changing public geometry.

## Reproduce

From the repository root, install with `python -m pip install .` or use `PYTHONPATH=.`. Only regenerating the plot requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/verify.py
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/curvature.py
python research/connected-cages/curvature.py --figure research/connected-cages/curvature.png
```
