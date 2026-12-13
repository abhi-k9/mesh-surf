# Tessellating a crease

Run `PYTHONPATH=. python research/connected-cages/creases.py --audit` from the repository root.

The [corner normal experiment](frames.md) found triangles spanning a 127° turn even after checking positional bounds. For the same ridge at u = 0.37 with chord tolerance 0.01, 69 of 270 triangles cross the ridge by default. Inserting constraints into the initial two triangles gives six triangles, zero crossings and a numerical error bound below 5 × 10⁻¹³. The extra vertex on the old diagonal is unnecessary for a full rectangle.

A knot of multiplicity equal to the degree can carry a tangent jump. Work in native chart coordinates. Insert each finite endpoint on existing edges or inside a triangle, then split all edges crossed strictly inside the interval. The two-edge split connects both intersections. A single crossing joins a vertex on the line. The split uses shared indices and separate UVs so later chord refinement preserves these edges. A cut can split the constraint into multiple retained pieces. No vertices are welded by comparing XYZ. As in ordinary trim triangulation, UV collapse or a nonmanifold result is an error.

## Rectangular panels

For a rectangular panel with no additional boundary sites, the fast path constructs two triangles per cell formed by full C⁰ lines. This brings the ridge down to four triangles. Only cut coordinates enter the grid. The initial budget is checked before allocating the Cartesian product.

| Controls on each axis of a degree-one square | Sequential triangle splits | Direct grid |
| ---: | ---: | ---: |
| 3 | 12 | 8 |
| 5 | 72 | 32 |
| 9 | 446 | 128 |

Counts in the middle column include all vertices introduced by cutting earlier diagonals, measured before chord tests. The audit checks the right column at zero refinement depth. Partial knot spans, trimmed holes, extra boundary sites and mixed charts keep the general split path to preserve their topology.

## Decimal endpoints and holes

On a cubic 13 by 13 panel, lower continuity at u = 0.1 from v = 0.5 to 0.9. The upper endpoint lies on the initial diagonal in decimal arithmetic. Computing the two signed areas separately in binary64 can give zero in just one orientation. Splitting only one side would create a hanging vertex. Use the same product-scale roundoff test in both orientations, restricted to interior diagonals with the target strictly inside both coordinate ranges. The knot endpoint remains exact. A displacement of 10⁻⁸ in u produces a separate crossing. Axis-aligned constraints and exterior boundaries stay fixed.

A second test cuts a radius 0.2 hole centered at (0.33, 0.67) from a planar panel. The remaining length of the u = 0.37 crease is 1 − 2√(0.2² − 0.04²), approximately 0.608082. Both banks together give twice this length within 10⁻⁸.
