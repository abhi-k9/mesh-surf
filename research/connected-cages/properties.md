# Joint surface integration

Run `PYTHONPATH=. python research/connected-cages/properties.py --audit`. Each query uses the same unit quarter cylinder, maximum depth 12 and absolute width 0.01 for each quantity in its respective units. The [analytic reference](mass.md) checks all three answers independently. The trim retains the full cylinder as two initial UV triangles.

| Domain | Subdivision | Separate element checks | Shared element checks |
| --- | --- | ---: | ---: |
| Panel | Quarters | 4027 | 1365 |
| Panel | Directional | 2995 | 993 |
| Trim | Quarters | 8082 | 2730 |
| Trim | Directional | 9456 | 4172 |

The joint calculation constructs derivative intervals once per element, then uses the same position, Jacobian range and mean-site sample for area, centroid and second moments. Area density scales mass and inertia. The centroid and its correction to the inertia tensor share one local calculation before adding the model origin.

Refinement compares each unfinished interval width with its own tolerance. For each property scale candidate scores by their batch maximum and weight these scores by the relative tolerance excess. Choose cells with the largest resulting scores. This heuristic can favor different cuts from a single-objective search. Every trial child counts even when a competing cut wins. The table measures element evaluations. Wall time also includes reducing moment intervals, selecting cuts and constructing initial cells. Use a single query when only one answer is needed.
