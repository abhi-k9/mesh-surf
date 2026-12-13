# From intersection paths to surface regions

[API example](../../README.md#extract-surface-regions) · [Chart cuts](../../mesh_surf/_cut_atlas.py) · [Face walks](../../mesh_surf/_arrangement.py) · [Partition](../../mesh_surf/_partition.py) · [Tests](../../tests/test_partition.py) · [Reproduction script](regions.py)

The smooth path through a crossing and the boundary of a region make different turns. At the center of a figure eight, following the tangent gives one path through both lobes. Keeping a single face on the left gives a separate loop around each lobe. The [intersection graph](graph.md) stores enough information for both operations.

![Two nested circles partition a panel into a disk, annulus and outer region. The two lobes of a figure eight share just a point. A single circular hole crosses all four chart boundaries of a flat grid.](regions.png)

Each fill represents one connected region. The dark curves are extracted hole boundaries. The dashed lines in the last panel indicate chart seams. The diagram uses the output polygons directly. In the middle example the two holes share a vertex. In the right example every individual chart piece has zero holes, yet the assembled exterior region has one.

## Construct the subdivision

The starting point is the doubly connected edge list described in Wein et al., [*2D Arrangements*, representation of arrangements](https://github.com/CGAL/cgal/blob/main/Arrangement_on_surface_2/doc/Arrangement_on_surface_2/Arrangement_on_surface_2.txt#L225-L348). A half-edge gives an edge a direction and identifies the incident face to its left. Here the arrangement lives separately in every chart. The implementation uses straight chords in UV, the existing oriented mesh topology and Python with NumPy.

1. **Select the sheet.** The same [graph edge](graph.md) carries a sequence of paired UV addresses. Pick the first, the second, or both for self-intersections. Evaluate those sites on the selected surface and check the stored positions. A mismatch beyond `tolerance` raises `ValueError`. The extractor also checks the selected input identity and the edit generations of both graph inputs. Recompute the graph after editing either input.
2. **Share seam vertices.** Work in a unit square per chart. A panel's knot rectangle maps to that square by independent positive rescaling. Orient each mesh edge by its two vertex IDs. If one incident chart measures distance $t$ along its perimeter, the other measures $1-t$. Combine the split coordinates from both charts and assign one vertex ID to each site with separate chart coordinates. This also covers the virtual quads used for triangle cages. Distinct sheets occupying the same world position remain separate.
3. **Validate chords.** Break the perimeter at the collected sites. A graph edge running along a seam marks the corresponding intervals on both sides. Sweep the segment bounding boxes and check candidate pairs for overlaps and crossings. An intersection between chord interiors needs an explicit vertex. The extractor declines to invent one because the model curves may be separated between samples.
4. **Walk faces.** Add both directions of each interior chord and the counterclockwise chart perimeter. Sort outgoing half-edges by angle. At the destination of each half-edge, take the clockwise predecessor of its reverse direction. This keeps the face on the left and allows several arcs between the same nodes. Discard the exterior of the chart square. Split walks at repeated vertices to separate touching rings.
5. **Attach holes.** For a closed ring $p_0,\ldots,p_n=p_0$, compute its signed area in a translated frame,

   $$
   A=\frac12\sum_{i=0}^{n-1}\det(p_i-p_0,p_{i+1}-p_0).
   $$

   Positive rings enclose chart pieces. For a negative ring, use the midpoint of a chord to find the smallest positive ring that strictly contains it. Strict inclusion excludes the matching opposite chord. Sum the signed areas of the shell and its holes in native UV units.
6. **Join charts.** Connect chart pieces only across uncut seam intervals of positive length. A vertex alone does not connect two open regions. To continue an outline across a seam, follow the opposite half-edge into the neighbor and take its successor. Internal seams disappear from the outline. Each output span retains its own chart and native coordinates. Its `edge`, `side` and `forward` fields preserve the graph correspondence, including the reversed description of a cut along a seam.

## Winding on a surface

All boundaries keep their region to the left. On a single chart `signed_uv_area` gives a signed winding check. Adding a shoelace term from one chart to an unrelated coordinate in its neighbor would give a meaningless value. A loop spanning several charts therefore returns `None` for that property.

For a connected orientable manifold with boundary, the Euler characteristic is $V-E+F=2-2g-b$ for genus $g$ and $b$ boundary components. A disk has characteristic one. The extractor checks each original connected component before choosing an outside. On a disk it builds the graph of regions meeting across cut intervals and counts the fewest crossings to the original boundary. A region's outer loop either meets that boundary along an interval or borders a region at smaller depth. Every hole leads inward. Check that each disk region has exactly one outer loop.

A closed cage, cylinder or surface with handles has no distinguished exterior in this scheme. Its loops have kind `boundary`. Chart pieces still have their local winding and holes. One longitudinal cut on a cylinder opens it into a connected sheet. Both sides of the cut occur in the same boundary walk. The result retains both with `simple=False`. An uncut closed cage has one region per component and no boundary loops.

`locate(u, v, chart=...)` tests closed polygons with an even–odd ray crossing rule and a separate point-on-segment check. It follows the seam identifications at edges and vertices. Querying the exact junction of four regions returns all four indices. Use a point in an open region if a unique selection is required.

## Measurements

The [audit](regions.py) compares 24 transformed pairs of polynomial and rational panels. It applies a common nonsingular transformation to the two sheets, preserving their UV correspondence. Twelve cases use a projective denominator, and twelve reverse the query order. The sections are a saddle, two junctions on a line, a figure eight and a line through a circle. The checks cover the expected counts, winding, total UV area and agreement between the two parameterizations. The analytic references include the circular segment area and the integral of each lobe of $y^2=x^2(0.36^2-x^2)$.

At `chord_tolerance=0.0005`, the largest total area error was below $1.2\times10^{-16}$ and the largest difference between corresponding sorted areas was below $1.1\times10^{-15}$. Individual polygon areas differed from the analytic regions by up to $3.63\times10^{-4}$. Shared chords cancel in the total even when they approximate a curved boundary poorly. In a standalone run the median extraction times ranged from 1.77 to 3.90 ms on Python 3.12 with NumPy 2.3.5 and one OpenBLAS thread. Those times exclude constructing the intersection graph.

The four-chart example cuts a flat two-by-two grid with a circle of radius 0.29 in a unit model square. Each local chart covers a quarter of the square. Divide the sum of the four native parameter areas by four before comparing with $\pi(0.29)^2$.

| Model chord tolerance | Chords | Absolute normalized area error |
| ---: | ---: | ---: |
| 0.002 | 32 | 0.001889 |
| 0.0005 | 62 | 0.0004792 |
| 0.000125 | 122 | 0.0001215 |
| 0.00003125 | 241 | 0.00003059 |

These values describe a sampled circle. They give no general area error bound. For a curved surface the physical area requires integration of $\|S_u\times S_v\|$ over the retained UV pieces.

## Failure modes

- `search_unresolved` or `singular_unresolved` leaves any extracted regions tentative. Inspect the corresponding boxes on the original graph. A successfully traced graph can still miss an entire component. Request `isolate=True` when looking for nested or disconnected curves.
- A truncated search, a trace issue or a coincident area withholds the partition. Review `graph.issues`, `graph.singular.regions` and both search reports. An isolated touch by itself cuts no area.
- A dangling cut inside a chart (`open_cut`), crossing without a shared vertex (`crossing`), overlapping chords (`overlap`), discontinuous span transition (`seam`), collapsed geometry (`degenerate`) or an inconsistent boundary walk (`connectivity` or `containment`) also withholds the result. A cutter ending in the interior of the selected sheet can leave just such an open slit.
- Coordinate comparisons use a small floating-point margin of $4096\epsilon$ in normalized charts. Very close features may merge or fail validation. The bounding-box sweep can still require quadratic work for many overlapping boxes. The winding tests and topology checks are numerical.

## Use a selected region

The [trimmed surface study](trim.md) restricts the original rational basis and derivatives to selected regions. It tests for boundary ambiguity and stale edits, then triangulates the retained domain across chart seams. Robust Boolean classification of overlapping volumes is a separate problem.

## Reproduce

Run at the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/regions.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/regions.py --figure research/connected-cages/regions.png
```
