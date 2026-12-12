# A locally editable surface for CAD

Follow-up work extends the construction to [connected cages, creases and local knots](../connected-cages/README.md) in `SplineMesh`.

**Recommendation.** Keep a flat rational LR B-spline basis for every cage that can start on one rectangular chart. Make each accepted insertion an exact change of basis. Put the burden of proof for smoothing and removal on a geometric error bound. Use a separate, testable extraction contract for extraordinary vertices. A local insertion experiment on isolated fans now satisfies some of that contract. [Experiment, derivation and checks](../unstructured-fans/README.md)

The design targets an approximating control mesh, local insertion without an unbounded stack of active levels, controllable continuity and inexpensive first and second derivatives. The review covers the original [panel implementation](https://github.com/abhi-k9/mesh-surf/tree/4a7f36770f9912e884ac42766ad424d77b849e74) and builds on the [first comparison and numerical examples](https://github.com/abhi-k9/mesh-surf/blob/aaa0fe837728b04afb15d237caf6f2272ba5ebe4/research/flat-cage-splines/README.md).

## What the literature changes

| Family or technique | Finding and consequence for this kernel |
|---|---|
| **LR B-splines** | Knot insertion on tensor B-splines with local knot vectors is a positive linear map. Duplicate children must accumulate their scales and homogeneous coefficients. Some meshes yield dependent functions. Support counting after each edit is part of the editing contract. [Dokken, Lyche & Pettersen](https://doi.org/10.1016/j.cagd.2012.12.005) · [Patrizi & Dokken on dependence](https://doi.org/10.1016/j.cagd.2019.101803) |
| **Non-nested supports and effective grading** | Theorem 2.7 links local independence to the cell count under specific mesh assumptions. The paper's constant-split assumption and the grading paper's condition C1 require equal multiplicities on aligned contiguous segments. A terminating crease can violate this. Use the direct span argument below for our mixed orders. Effective grading is attractive for automated refinement where cell aspect ratio matters. Its prescribed refinement patterns place additional limits on arbitrary cursor positions. [Patrizi et al., §2](https://arxiv.org/abs/2001.11236) · [Patrizi, §§2–3](https://arxiv.org/abs/2110.00880) |
| **Reachable minimally supported splines** | The odd-degree construction uses degree $2s+1$ and internal multiplicity $s+1$. In the cubic case this gives C¹ and groups of four functions with the same support. A recent preprint relates this family to LR refinement of a bilinear layout. This makes a C¹ layout an interesting independent benchmark. Converting every simple cubic line to a double one would surrender the default C² joins and increase control count. [Pan, Zou & Jüttler](https://doi.org/10.1016/j.cagd.2024.102389) · [Patrizi, §§4–7, preprint](https://arxiv.org/abs/2511.23412) |
| **Hierarchical and truncated bases** | Admissibility can bound how many levels contribute at a point. Construction, coarsening and truncation still require level relationships. Use their locality principle and explicit admissibility checks while storing a single active set. [Buffa & Giannelli](https://arxiv.org/abs/1502.00565) · [Wei, THU-splines](https://arxiv.org/abs/2104.00090) |
| **Unstructured T-splines** | Direction indices and edge splits control propagation on a general quad complex. Maier et al. prove linear refinement complexity under their rules and require uniform neighborhoods around extraordinary nodes for global analysis suitability. Their appendix explicitly identifies the geometry-transfer problem for non-nested spaces. Wei et al. provide positive design masks for multiple extraordinary vertices per face. This makes them a basis for tests of control transfer. [Maier, Morgenstern & Takacs, §§5–6 and appendix](https://arxiv.org/abs/2109.00448) · [Wei et al., §§2–3](https://arxiv.org/abs/2103.05726) |
| **Refinable extraordinary constructions** | Splitting Bézier elements preserves geometry. Independent new controls still require a compatible smooth space. The THU projection accepts small negative basis values to obtain refinability. A signed basis needs a new bounding argument for hull rejection and rational denominators. Our experiment instead enriches a fixed positive fan with a compact function and explicitly retains the old span. [Peters, §4](https://doi.org/10.5802/smai-jcm.57) · [Nguyen & Peters](https://doi.org/10.1016/j.cagd.2016.02.009) · [Wei, §3.2](https://arxiv.org/abs/2104.00090) |
| **Triangles and mixed degrees** | Powell–Sabin macrotriangles provide triangular spline spaces and local subdivision methods. Combining these with bicubic quads would require trace, derivative and control transfer rules along mixed edges. Toshniwal's positive quadratic quad–triangle space has C⁰ joins in unstructured regions and non-nested refinement. U-splines offer local degree and continuity choices under grading and separation constraints. Keep degree selectable per chart axis until a joint transfer can be verified. [Cubic triangular representation](https://doi.org/10.1016/j.cagd.2015.05.002) · [Local subdivision](https://doi.org/10.1016/j.cagd.2006.02.002) · [Quad–triangle basis](https://doi.org/10.1016/j.cma.2021.114174) · [U-splines](https://www.osti.gov/servlets/purl/1906184) |

## What a valid panel edit guarantees

Let $B_i$ be a tensor B-spline with local knots, $\gamma_i$ its positive scale and $w_i$ its positive weight. Put $N_i=\gamma_i B_i$. There is a single map on the whole chart,

$$
S(u,v)=\frac{\sum_i N_i w_i P_i}{\sum_i N_i w_i}.
$$

The rational basis is nonnegative and sums to one. Moving a control by $d$ with weights fixed moves each point by its rational basis value times $d$. A local control hull bounds positions. Evaluating a Bézier net is an equivalent restriction of this map. A plane on one side of all the dehomogenized cell controls can be rejected. Convexity gives neither injectivity nor a count of intersections with an arbitrary ray. The current plane query is broad phase only. [The NURBS Book](https://doi.org/10.1007/978-3-642-59223-2) · [Bernstein-form intersection](https://doi.org/10.1016/0010-4485(86)90130-2)

### Local independence and real continuity

1. An open tensor basis spans every polynomial of bidegree at most $(p,q)$. Replacing a parent by its two children through the univariate knot identity preserves that span. Merging identical children with a positive scale preserves it too. Coarsening constructs its candidate from the remaining full lines and repeats these splits.
2. On any open cell each resulting function restricts to a single tensor polynomial. The local set must span all $(p+1)(q+1)$ dimensions by step 1. Exactly this many active functions imply independence there. Multiplying by individual positive weights and dividing by a shared positive denominator preserves independence. The argument uses exact arithmetic. Very small spans can give ill-conditioned restrictions even with a valid count.
3. When the line order is $m$, a crossing basis has at least $C^{p-m}$ continuity in that direction. A basis ending on the line can also carry the derivative jump. The editor requires an actual local knot of multiplicity $m$ over each affected segment. Smoothing the middle half of a short C⁰ feature previously left two labeled crease ends although every surviving function there was C². Such a request now fails atomically.
4. For insertion the old basis equals the transpose of the control transfer applied to the new basis. `verify.py` checks this on all Bernstein coefficients in four successive layouts. At each step the test applies the split to identity vectors and compares with direct restriction of the old functions. The peak coefficient difference was $1.67\times10^{-16}$. This tests all control directions in those layouts.

### Reversibility and geometric tolerance

Increasing multiplicity leaves the shape unchanged until a control is moved. Reducing multiplicity can make the edited shape impossible to represent exactly. Setting continuity to the degree requests zero multiplicity, including merging compatible adjacent rectangles. A transverse T-junction must retain its supporting edge. Unaffected controls keep their coordinates and IDs. Handle IDs of retired functions are never recycled. [Knot removal for parametric curves and surfaces](https://doi.org/10.1016/0167-8396(87)90013-6)

The original fit assembled dense blocks for every affected Bézier cell against every free coefficient. The replacement constructs a common refinement, cancels identical columns and solves the sparse inverse insertion map in independent connected components. Each component uses a local origin, relative homogeneous residuals and column scaling. This avoids giving disproportionate influence to large weights. A failed rank check or nonpositive weight rejects the fit. This least-squares proposal can be conservative. Rejecting it leaves open whether some other fit meets the tolerance.

For the old and proposed homogeneous nets $(X,W)$ and $(Y,V)$ on each common cell, the displacement is

$$
S_{\rm new}-S_{\rm old}=\frac{(Y-X)W-(V-W)X}{VW}.
$$

Use the Bernstein product identity $B_i^p B_j^p=\binom{p}{i}\binom{p}{j} B_{i+j}^{2p}/\binom{2p}{i+j}$ along each axis. The result has positive denominator coefficients. The maximum norm of the resulting Euclidean displacement controls bounds the displacement at **every parameter**. The kernel evaluates that bound for up to 128 net coefficients per cell. Above that size it uses a cheaper triangle inequality to limit memory. The test is in model units with a per-cell floating-point allowance of $128\epsilon$ times the largest absolute old cell coordinate relative to the working origin. This is a real-arithmetic bound evaluated in floating point. Formal interval certification would require outward rounding. It controls position only. Tangent, curvature and topology checks are separate. [Related difference bounds](https://doi.org/10.1016/j.cag.2004.04.010)

## Implementation findings

| Observation | Change |
|---|---|
| Extracting then differencing nearly equal Bézier ordinates magnifies roundoff as the inverse square of the cell width. | On narrow cells differentiate each local B-spline using its supporting knot differences before extraction. Other cells retain the lower-cost difference nets. A support wider than twice the spline order times the cell width triggers this path. |
| Per-cell Python calls dominated distributed batches. | Use interval lookup when the Cartesian grid has at most four times the cell count, otherwise use a spatial tree. Gather cached nets in bounded chunks for NumPy matrix multiplication. |
| Local edits rebuilt every support list, reverse index, and extraction cache. | Recompute support tuples over changed keys and split or merged cells. Reuse untouched matrices and geometry. Query support rectangles for drag invalidation. Consumed preview receipts release the candidate layout. |
| The initial mixed-cage subdivision averaged large translated coordinates before centering. | Remove the common offset before applying any stencil and add it back for returned positions. On a translated triangle embedded in a quad grid, the earlier unit normal drifted by about 0.014 at a shift of $10^{14}$. The new test requires agreement within $10^{-13}$ for exactly representable translated inputs. |

### Measurements

Single-process Python 3.12.14 with NumPy 2.3.5, one OpenBLAS thread. Warm medians in milliseconds, comparing commit `4a7f367` and the revised tree in separate processes on the same machine. Each batch uses 10,000 uniformly distributed parameters on a rational panel after one local insertion. Each query includes point location. Seven repetitions for batches and insertion previews, 51 for the drag and three for full-span smoothing. The drag sets one control and queries one normal. Results exclude rendering and cold extraction.

| Operation | 68 cells before | 68 cells revised | 1,028 cells before | 1,028 cells revised |
|---|---:|---:|---:|---:|
| Positions | 16.23 | 4.33 | 120.52 | 8.46 |
| Normals | 32.35 | 9.63 | 198.43 | 15.41 |
| Positions and five partials | 51.52 | 15.23 | 307.14 | 24.58 |
| Drag and one normal | 0.278 | 0.304 | 0.363 | 0.294 |
| Local insertion preview | 2.66 | 0.98 | 27.22 | 3.58 |
| Full C² restoration preview | 18.79 | 10.06 | 100.49 | 52.55 |

Both panel sizes added one independent control and reported 32 affected cells. Topology previews still scan the mesh and can try several candidate lengths. The small-panel drag was slightly slower on this run. The timings support the batch improvement. They give no real-time bound for individual edits or irregular layouts.

| Inserted span width | Original error in $S_{uu}$ | Revised error |
|---|---:|---:|
| 1e-4 | 2.09e-7 | 2.45e-13 |
| 1e-7 | 8.38e-2 | 2.49e-13 |
| 1e-10 | 3.36e4 | 2.48e-13 |
| 1e-13 | 8.19e10 | 1.74e-13 |

Errors are Euclidean differences from the original derivative at the same parameter before insertion. The fixture adds one very short span beside a regular knot. Closely repeated knots with intrinsically tiny basis supports can still be ill-conditioned.

### Reproduction

Run from the repository root using only NumPy and Python.

```sh
python -m unittest discover -s tests -v
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python research/kernel-audit/verify.py
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python research/kernel-audit/measure.py
OPENBLAS_NUM_THREADS=1 python research/unstructured-fans/probe.py
OPENBLAS_NUM_THREADS=1 python research/unstructured-fans/insertion.py
```

To time the baseline, point `PYTHONPATH` at a separate checkout of `4a7f367` when launching the same `measure.py`. The seeded audit generated 288 proposals across four bidegrees. Of the 173 accepted, 125 changed the layout. It checked nonnegative extraction, partition of unity, support coverage, the active count and sampled displacement against the bound. A separate comparison with `lrspline` 1.15.1 at 250 parameters per accepted configuration gave maximum differences below 2e-15 for positions, 3e-14 for first derivatives and 2e-12 for second derivatives on the final reference run. The comparison used positive weights and edited controls between refinements.

## Remaining design constraints

- The public panel starts from one rectangular chart. A T-junction solves the original row-propagation problem on that chart. A closed arbitrary cage requires compatible charts at irregular points.
- The isolated-fan transfer experiment adds one central handle at a time, with at most two of the added handles contributing to any cell. It costs 15 additional cells per incident face per insertion. Boundary and crease rules, off-center detail and neighboring irregular vertices still require geometric checks. [Results and limits](../unstructured-fans/README.md)
- For CAD interrogation, the practical gap after broad-phase rejection is reliable treatment of tangencies, overlaps and multiple roots. Editing guarantees concern the parameterized geometry. Curvature quality and self-intersections also depend on handle placement.
