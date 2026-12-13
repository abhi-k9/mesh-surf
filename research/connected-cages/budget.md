# Integration versus mesh resolution

Run `PYTHONPATH=. python research/connected-cages/budget.py --audit` from the repository root. The unit quarter cylinder has exact mass π/2 for unit sheet density. Use initial chord 1, normal tolerance 0.35 radians, bounded chord and angular errors, and absolute mass error 0.01. Each row checks the final mass discrepancy against the analytic reference.

| Integration cap | Adaptive checks | Triangles | Candidates | Decisive result at same cap |
| ---: | ---: | ---: | ---: | --- |
| 682 | 682 | 896 | 4 | Undecided |
| 1000 | 998 | 288 | 3 | Undecided |
| 1500 | 1498 | 96 | 2 | Undecided |
| 3500 | 2730 | 96 | 2 | Undecided |

All four adaptive searches pass. The [original comparison](properties.md) used 99,998 checks to establish that the first mesh narrowly missed the limit. The adaptive search can postpone that decision. It never calls an unresolved candidate a pass.

- In the interior of the work budget, a straddling interval at most one tolerance wide can trigger a finer candidate. When the search reaches its integration limit, try another mesh only if the radius of every requested reference box fits its error tolerance.
- Step below the current chord residual to avoid repeating the same geometry. Reuse the existing spline partition and all geometric constraints.
- If a speculative cut hits a meshing limit, retry the previous completed mesh with the remaining budget. Inspect `fallback_reason` in the pass history.

A lower integration cap may buy fewer evaluations at the cost of many more triangles. This table measures counts for a single rational example. Choose the decisive policy when testing a particular coarse mesh matters. Select adaptive mode when any conforming sheet meeting the limits will do.
