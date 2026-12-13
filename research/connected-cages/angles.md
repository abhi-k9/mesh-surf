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
