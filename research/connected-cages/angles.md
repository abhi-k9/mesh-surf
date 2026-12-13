# Measuring triangle normal error

Run `PYTHONPATH=. python research/connected-cages/angles.py --audit`. On the unit square the quadratic bowl z = (x − 0.5)² + (y − 0.5)² has normal direction (1 − 2x, 1 − 2y, 1). Compare the oriented triangle normal to this direction at each corner.

| Chord tolerance | Triangles | Worst corner |
| ---: | ---: | ---: |
| 0.2 | 8 | 35.2644° |
| 0.05 | 32 | 19.4712° |
| 0.01 | 128 | 10.0250° |
| 0.002 | 512 | 5.0512° |

A fixed chord tolerance gives different angular accuracy as model scale changes. These measurements use the stored vertices, so welding and rounding affect the result. The calculation scales triangle tangents separately before taking their cross product. Using `atan2` of cross length and dot product preserves small angles and distinguishes reversed facets. The audit checks agreement with an independent cosine calculation within 10⁻¹² radians. Corner tests alone can miss an interior peak.
