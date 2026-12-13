# Measuring triangle normal error

Run `PYTHONPATH=. python research/connected-cages/angles.py --audit`. On the unit square the quadratic bowl z = (x − 0.5)² + (y − 0.5)² has normal direction (1 − 2x, 1 − 2y, 1). Compare the oriented triangle normal to this direction at each corner.

| Chord tolerance | Triangles | Worst corner |
| ---: | ---: | ---: |
| 0.2 | 8 | 35.2644° |
| 0.05 | 32 | 19.4712° |
| 0.01 | 128 | 10.0250° |
| 0.002 | 512 | 5.0512° |

A fixed chord tolerance gives different angular accuracy as model scale changes. These measurements use the stored vertices, so welding and rounding affect the result. The calculation scales triangle tangents separately before taking their cross product. Using `atan2` of cross length and dot product preserves small angles and distinguishes reversed facets. The audit checks agreement with an independent cosine calculation within 10⁻¹² radians. Corner tests alone can miss an interior peak.

## Refining for angles

With chord tolerance fixed at 0.2, check the three corners, three edge midpoints and centroid in each triangle. The normal tolerance is specified in radians and converted here for readability.

| Target | Triangles | Largest sample |
| ---: | ---: | ---: |
| 15° | 132 | 14.3041° |
| 8° | 400 | 7.8831° |
| 5° | 592 | 4.8833° |
| 2° | 5056 | 1.9607° |

The quartic ridge z = 6u²(1 − u)² has horizontal endpoint and midpoint tangents. Even a check at all corners and edge midpoints of the initial two triangles can report zero. Their centroids catch the changing slope. Seven samples can still miss narrower features. A positional bound supplies no bound on derivative variation.

## Paired faces

The gap between traces can be small while surface normals rotate rapidly along them. Test endpoint rotation independently on each trace before fixing a shared edge. A wall cutting a parabolic sheet gives 11 initial trace vertices and 17 after refinement to 0.15 radians with gap tolerance 0.01 and chord tolerance 0.05. The two sides still share the same IDs. Each rim triangle must pass the angular test against its own surface.

Splitting the other two edges of a triangle beside a fixed chord can progressively flatten it. For angular refinement of pairs, try local diagonal changes on convex pairs that improve the lower signed area divided by sum of squared side lengths in normalized parameters. Do not cross chart, region or crease boundaries or introduce another seam-to-seam diagonal. Discard reusable position bounds when connectivity changes. This is a quality heuristic. A failed face check still withholds the pair.
