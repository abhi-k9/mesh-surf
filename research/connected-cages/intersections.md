# Spatial bounds and contact on edited splines

[API and example](../../README.md#find-contacts-and-self-intersections) · [Enclosures](../../mesh_surf/_spatial.py) · [Shared boundaries](../../mesh_surf/_adjacency.py) · [Search](../../mesh_surf/_intersect.py) · [Regression tests](../../tests/test_spatial.py) · [Reproduction script](intersections.py)

The [local diagnostics](diagnostics.md) check tangent rank, projected orientation and curvature limits. A globally overlapping surface can have two independent tangent directions at every point. A separate search compares regions that can meet in model space, including regions within the same polynomial cell.

![A loop in a cubic sheet crosses at x equal to one sixteenth. The corresponding two vertical lines in parameter space have u equal to one quarter and three quarters.](intersections.png)

Take $t=u-1/2$ and the single tensor cell

$$
X(u,v)=(t^2,\ v/4,\ t(t^2-1/16)).
$$

The derivative in $u$ has first and third components $2t$ and $3t^2-1/16$. These cannot both vanish. The other derivative is parallel to the y axis, so the local rank check passes. Yet $X(1/4,v)=X(3/4,v)$ for every $v$. The orange dots are site pairs returned by `intersections(surface)`. Their distribution depends on subdivision and the solver. The continuous lines in the figure come from the analytic solution.

## Spatial bounds after edits

Start with the live homogeneous Bézier nets of the panel knot cells or connected chart half-cells. Include local knot corrections by restriction and degree elevation. Split at the scales of nested edits, and enclose the compact profiles, one-sided crease tapers and irregular coordinate changes as in the [diagnostics study](diagnostics.md). The resulting computational rectangles carry the original chart IDs and UV coordinates.

For a rectangle, write the homogeneous map as a Bernstein combination plus the remaining displacement $\Delta$. Since the basis sums to one,

$$
H(u,v)=\sum_i b_i(u,v)\big(H_i+\Delta(u,v)\big).
$$

Each coefficient plus its displacement lies in a four-dimensional interval box. When every weight interval stays positive, divide the spatial intervals by the weight intervals. At each site the projected surface point is a convex combination of these projected coefficients. A bounding box containing all their intervals therefore covers the surface. If a coefficient weight interval reaches zero, enclose the entire homogeneous sum first. The minimum active control weight gives a positive lower bound on the actual denominator through the nonnegative partition of unity.

All positions are bounded relative to a nearby anchor. Bounds include a scale-dependent floating-point margin and the endpoints are expanded by one representable value. This is a numerical implementation of conservative bounds. It uses ordinary floating-point arithmetic without directed rounding. The [translated contact study](contact_precision.md) checks shared coordinates for large offsets. Poorly conditioned weight ratios and large extents within one model can still affect the bounds.

## Pair search

1. For separate surfaces, test the two control cage boxes before any detailed extraction. Build a temporary bounding volume hierarchy by splitting the initial pieces at the median along the widest spatial axis. Visit overlapping node pairs. A self query only needs each unordered pair once, including each piece paired with itself.
2. Reject boxes with an axis gap exceeding the model-space tolerance. Also try local normal directions and in-plane axes perpendicular to the estimated tangents. Approximate axes only choose directions to test. Rejection uses the full projected bounds of both regions.
3. For topologically separate pieces, solve $X(u,v)-Y(s,t)=0$ in coordinates scaled to two unit squares. Use the four analytic tangent columns, a minimum-norm least squares step, active bounds and backtracking. A witness requires evaluated positions within tolerance. The solver can stall at tangencies or stationary points. Failure alone never establishes separation.
4. If still uncertain, subdivide the larger available piece and repeat. For a piece paired with itself, compare all ten unordered pairs of its four children. Split the derivative nets directly. For short, translated knot spans, a rounded parameter midpoint can differ from an exact half. Both the local and spatial checks restrict to the actual child coordinates in that case.

The hierarchy and child nets belong to the current query. They never create control IDs, change the cage or become a stack of persistent refinement levels. Results are snapshots. Query again after moving or reweighting a control.

## Distinguishing seams from self-contact

Neighboring rectangles meet by construction. Discarding the whole pair would miss cases where the surface doubles back across that same join. Accepting a coincident point on the shared edge would flag every ordinary seam.

The checker uses the intervals of $A_i=H_{xyz,i}-Xw_i=wX_i$ for each tangent. Positive rescaling of an entire interval preserves the directions it can contain. Two sites in the same rectangle or two touching rectangles admit a path monotone in each parameter, passing through the common boundary. This also works across a T-junction by choosing a point on the shared segment between the two tangential coordinates. For different charts sharing an edge, first reverse the second edge axis and unfold the two inward directions.

The endpoint difference is an integral of signed tangents along this path. To exclude a zero difference, test whether all contributing tangent intervals fit strictly inside one open half-space. Test both relative sign choices for the two parameter increments. Reversing the path handles the other two cases. At a shared vertex of different charts, compare the outgoing directions from the first corner with the negatives of the outgoing directions from the second. Each test uses candidate directions derived from the interval centers, then verifies the minimum dot product of each entire interval.

When this sufficient condition fails, subdivision can separate off-seam contacts from the shared parameter sites. Only disjoint parameter regions can produce a self-contact witness. A singular corner, a folded join or extreme skew can leave boxes undecided. A self query aims to detect repeated positions. It does not test a clearance envelope around the same sheet. Separate surfaces can be queried with a positive gap tolerance.

## What a report establishes

* `contacts` contains representative site pairs within the requested Euclidean tolerance. Each pair carries both chart IDs, parameter coordinates, positions and their distance. Several witnesses may belong to one crossing. One witness can also stop the search in a box containing several components.
* `unresolved` holds box pairs that could still intersect after subdivision. Increase `max_depth` or inspect those locations. Each split creates up to four children per piece, so nearly coincident sheets and degenerate cells can be expensive.
* `truncated` records a stop at the overlapping-pair budget. Increasing `max_pairs` allows more work. The budget applies after broad-phase pruning and does not limit initial cell extraction.
* `clear` requires no witnesses, unresolved boxes or budget stop. It applies to the selected charts and the current geometry. A match at positive tolerance can include a small gap. Coincidences and tangencies need separate geometric classification before trimming.

## Verification and performance

The audit combines vertex, edge, face, nested, crease and local knot edits with control movement and weight changes. It covers a cube, a mixed pair of faces and an open valence-five fan under the cubic, quintic and G² rules. All **291,600** tested positions fell inside the corresponding boxes, including boundary sites. The median tree matched exhaustive enumeration of **257,895** initial piece pairs at both zero and 0.02 tolerance. These comparisons check enumeration and sampled enclosures independently.

The analytic loop yielded 28 witness pairs with a largest positional residual of $1.42\times10^{-14}$ model units. All 12 randomly rotated, scaled and translated versions yielded witnesses, with maximum residual $3.2\times10^{-14}$. The tests also cover a tangent bowl, a near miss that needs subdivision, a true overlap between adjacent charts, a seventh nested edit, a repeated knot and a five-ulp knot span.

The edited cube example uses rational weights, moved smooth and crease handles and one local knot region. Representative medians of seven warm calls on Python 3.12 with NumPy 2.3.5 and one OpenBLAS thread were

| Query | Outcome | Time |
| --- | --- | ---: |
| Single cubic cell, self check | Interior crossing | 97 ms |
| Edited G² cube, self check | 100 initial boxes, 1,137 pairs visited, clear | 221 ms |
| Edited cube and cutting plane | 8 witnesses, no undecided pairs | 93 ms |
| Edited cube and distant plane | Excluded by control boxes | 0.04 ms |
| 900 bilinear panel cells | All spatial boxes | 32 ms |

The [curve tracer](tracing.md) can follow regular crossings from these sites while retaining the search report. Enable [component isolation](isolation.md) to look for other crossings within the same box. A completeness guarantee, resolution of coincident areas and construction of trims remain open.

## Reproduce

Run from the repository root with the package installed. Plotting uses Matplotlib. All other operations require only NumPy.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python research/connected-cages/intersections.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/intersections.py --figure research/connected-cages/intersections.png
```
