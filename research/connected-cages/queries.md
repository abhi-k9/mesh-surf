# Signed distance and closest points on solids

A [classified solid](solid.md) already knows how its boundaries nest. `query_solid` uses that information to tell whether a point lies in material, an enclosed void, the exterior or on the boundary. The answer includes the closest position on the tessellation. For an assembled shell it also identifies the source spline and gives a UV estimate.

[Python example](../../README.md#query-points-and-signed-distances) · [Query](../../mesh_surf/_solid_query.py) · [Search](../../mesh_surf/_nearest.py) · [Triangle projection](../../mesh_surf/_projection.py) · [Tests](../../tests/test_solid_query.py) · [Audit](queries.py)

![Signed distance through a torus with a post and a cavity, and a graph comparing distance error with point error after evaluating the source spline at the returned UV](queries.png)

The section at left cuts the torus at $y=0.04$. The post through the central opening is a separate body. Both the cavity on the right and the open space around the post have positive distance. The location label distinguishes them. At right, the error in distance to a curved bowl falls as the tessellation gets finer. The error in the corresponding point on the spline can increase between successive refinements.

## Find the closest triangle

1. Keep the [triangle tree](../../mesh_surf/_triangle_tree.py) and face-to-component map from classification. Process points in batches of up to 8,192. Each point carries its own best upper bound. Distance to a box bounds the distance to its triangles from below. A vertex from the first triangle in the box gives an upper bound. Discard a box only if its lower bound exceeds the current upper bound.
2. At a leaf, translate the triangle by the negative query position and scale its largest coordinate magnitude to one. Estimate a nearby point $w$ on the triangle with convex weights. Its length is an upper bound in scaled coordinates. For any unit vector $n$, every point on the triangle projects to at least $\min_i n\cdot v_i$ along $n$. Use the direction of $w$ for this lower bound. Widen the floating-point bounds before pruning. A poorly chosen direction costs extra tests. Unusable bounds retain candidates.
3. For each finalist, place the binary64 coordinates on a common integer lattice. Use vertex, segment and face region tests following Ericson, [Real-Time Collision Detection](https://realtimecollisiondetection.net/books/rtcd/), §5.1.5. Keep barycentric weights as integers with a common denominator. Compare squared distances by cross multiplication. Exact ties select the lowest original face row, including ties across components.
4. Compute distance from the displacement before rounding the closest XYZ position. Reverse the weights when classification reversed a cavity triangle. Interpolate that triangle's three UVs with these weights. A seam can have several valid addresses, so changing the row order can change which one is returned.

The final feature and tie tests use integer arithmetic. The pruning margins are floating-point safeguards without a formal error certificate. Distances are in model units. A nonzero displacement whose length cannot be represented as a finite positive float raises an error.

## Decide which side contains the point

For a point $p$ off the boundary, let $q$ be any closest surface point. The open segment from $p$ to $q$ cannot meet a boundary because that intersection would be closer. All other components therefore enclose $p$ exactly when they enclose $q$. The number of boundaries enclosing $p$ is the depth of the selected component plus one if $p$ is inside that component.

For a face interior, the sign of the normal dotted with $p-q$ decides this last bit. Use the checked shell's outward orientation for each component, before reversing cavities. For a closest edge or vertex, a single face normal can give the wrong answer. Count signed crossings on just that component using the [vertical ray test](../../mesh_surf/_containment.py) with a symbolic $(t,t^2)$ shift in the horizontal plane.

| Condition | Location | Distance |
| --- | --- | --- |
| Zero displacement | `boundary` | Zero |
| Odd count | `material` | Negative |
| Positive even count | `void` | Positive |
| Zero count | `exterior` | Positive |

There is no tolerance band. A point on the design spline can lie to either side of the tessellation. Rebuild the shell and classification after changing the geometry.

## Independent checks

The audit compares 192 probes under each of eight transforms of a torus with a separate post and a cavity. It includes shear, reflection, nonuniform scale, rotation, translation and shuffled face order. The reference considers every triangle's plane projection when inside the triangle and all three clamped edge projections. It sums oriented solid angles over the independently outward components to determine enclosure.

All **1,536 locations and signs** agreed. Maximum absolute distance disagreement was $8.89\times10^{-16}$ model units or less. Maximum Euclidean disagreement between closest points was below $10^{-15}$. The regression tests also cover exact face ties, a wall with only one representable coordinate between its sides, cavity corners, batch boundaries and source recovery on all six charts of a weighted G² cage.

## How accurate is the source UV?

Use a [synchronized cap](sync.md) over the graph $z=1.75(\rho^2-0.32^2)$, with $\rho$ measured from $(0.48,0.53)$. Pick 512 sites with $\rho\leq0.23$ and move each 0.025 units along its outward normal. Convexity makes the original site the unique closest point on the analytic solid. All queries selected the curved source. The gap tolerance was one quarter of the chord tolerance.

For query distance $d$, closest triangle point $q$, spline evaluation $s$ at the returned UV and original site $x$, the last three columns give maxima in model units.

| Chord tolerance | Triangles | Distance error $\lvert d-0.025\rvert$ | Gap $\lVert s-q\rVert$ | Site error $\lVert s-x\rVert$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.008 | 614 | 0.006118 | 0.007178 | 0.013157 |
| 0.004 | 1,624 | 0.002800 | 0.002828 | 0.002988 |
| 0.002 | 3,202 | 0.001531 | 0.001845 | 0.005814 |
| 0.001 | 8,836 | 0.000707 | 0.000708 | 0.001570 |
| 0.0005 | 18,522 | 0.000382 | 0.000446 | 0.002956 |

At the finest setting, the maximum site error is nearly eight times the maximum distance error. A tangential shift can change the closest position substantially while changing the distance very little. Treat the UV as an initial estimate for CAD operations that need an accurate spline location. These measurements apply to the sampled bowl interior and give no bound at a trim or crease.

## Query time

One run with Python 3.12.14 and NumPy 2.3.5, using the same 3,000 uniformly distributed points in $[-3,3]^3$ for each triangulated torus. Times are medians of three calls including result construction. The timer started after classification and tree construction for each mesh. These raw shells have no UVs.

| Triangles | Batch time | Points per second |
| ---: | ---: | ---: |
| 288 | 225.68 ms | 13,293 |
| 2,048 | 264.92 ms | 11,324 |
| 18,432 | 408.70 ms | 7,340 |
| 73,728 | 623.89 ms | 4,809 |

The retained tree and labels take space linear in triangle count. The traversal avoids storing a point-by-triangle matrix. Overlapping boxes and many equal distances can still require visiting every triangle for a point.

## Next step

Refine the recovered UV directly on the original trimmed spline. Minimize squared distance using analytic tangents and a step constrained to the retained region. Compare candidates on trim curves, corners and neighboring charts, including both sides of creases. Report convergence and the residual, and test the result against the analytic bowl and known boundary minima. A converged local solve alone cannot certify a global minimum.

## Reproduce

Run at the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/queries.py --audit
python research/connected-cages/queries.py --figure research/connected-cages/queries.png
```
