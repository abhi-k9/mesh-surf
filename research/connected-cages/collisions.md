# Continuous collision checks for spline edits

The weights and basis stay fixed. For each site the position is the linear
interpolation of its two endpoint positions. The union hull of endpoint
boxes therefore contains the whole motion. Two such hulls can overlap even
when the sites remain far apart at every common instant.

For each coordinate, subtract the upper bound on one sheet from the lower
bound on the other sheet at both endpoints. The interpolant of those two
differences is a lower bound on every signed gap at the same drag fraction.
Intersect the six linear inequalities allowing the requested distance and
roundoff padding. An empty interval excludes the pair. Otherwise the
reported interval encloses possible contact times. Its endpoints need
not be actual contacts. All checks use numerical floating-point bounds.

## Bound and refine possible contact times

For skew cells the coordinate slabs can overlap. The same inequalities
hold along any fixed unit direction. Try endpoint normals and in-plane
directions perpendicular to the local tangent estimates. Project the
coefficient boxes relative to a shared origin at both endpoints. A normal
can change during the drag, so interpolating gaps measured along two
different endpoint normals would be unsafe.

Set `max_depth` to quarter ambiguous cells at both endpoints. A child
inherits its parent's possible time interval. Depth is per side and
`max_pairs` counts all narrow-phase visits including children. The default
depth of zero keeps a first screen inexpensive.

`max_probes` enables numerical witnesses in ambiguous pairs. Each `CollisionWitness` stores a drag fraction and a measured `Contact`. A witness blocks the edit. It need not be the first touch. A failed probe never excludes a pair. By default only bounds are computed.

Each probe adjusts four UV coordinates and one common time using a damped least-squares step in normalized coordinates. Inward derivatives keep each probe on its own side of creases. Only a measured distance at or below the tolerance is accepted.

## Limit a drag and combine guards

`limited = move.limit_collisions(steps=8, max_depth=1)` checks the full
motion, then the initial configuration and shorter drags if needed.
`limited.apply()` requires a clear check even at zero. A pre-existing
contact may prevent any clearance claim. A rejected fraction may reflect
loose bounds. Bisection selects a confirmed prefix without guaranteeing
that it is the longest one.

With `affected_only=True`, a pair must contain at least one cell covered by the edit. A separate tree represents the untouched cells so stationary pairs are never compared. Use this option only if existing stationary contacts are acceptable or already excluded.

Set `against=obstacle` to compare with a separate stationary panel or mesh. This compares all cross-surface pairs, including coincident UVs. It skips the self query. The guard expires if either surface changes or the obstacle is released.

To check the cage itself and several obstacles, pass a nonempty tuple
or list of checks. Every report is validated before writes.

```python
checks = [move.check_collisions()]
for obstacle in obstacles:
    checks.append(move.check_collisions(against=obstacle))
move.apply(guard=move.check_motion(), collision_guard=checks)
```

## Synchronize two moving surfaces

`first.check_pair(second)` compares two moves on distinct surfaces at equal drag fractions. A clear result for synchronized travel cannot authorize a single edit. Use `report.covers(first, second)` in the original order to check validity. This query covers cross-surface contact only.

`first.apply_pair(second, check=report)` checks both plans before writing
either cage. `first_limits` and `second_limits` are optional dictionaries
with the same limits and guards as `apply`. Use them for each part's local
orientation, self-contact or static obstacle requirements. Apply the two
motions together in the editor. The library assumes exclusive edit access.

Use `limited = first.limit_pair(second, steps=8)` to shorten both edits together. The two checked plans are `limited.move` and `limited.partner`. Calling `limited.apply()` reuses their paired check and accepts `first_limits` and `second_limits`.

For both searches, `total_pairs` caps narrow-phase pair visits across all trials. `max_pairs` still applies to each trial. A global budget stop returns the best checked plan so far. Even a zero-budget trial can establish separation if the spatial trees have no candidates. Tree construction and broad-phase traversal are outside this count.

`report.first_possible` is a lower bound on the first possible contact fraction over included pairs. It is zero for a truncated search and `None` after full exclusion. When present, `report.earliest_witness.fraction` gives a measured upper endpoint. The interval may include ordinary clearance before entry into the tolerance band.

For four or more steps, the search first tries the two grid fractions bracketing `first_possible` where available. Both proposals are checked with rounded controls. When they bracket a transition at the requested resolution, the search ends early. Otherwise it continues by bisection within the trial budget.

## Local injectivity during travel

The two native partials are also affine in time. Any linear functional
positive on both endpoint tangent enclosures remains positive in between,
even when the endpoint cones are independently normalized. For each sign
pattern of a monotone parameter path, the chord test seeks a direction
with positive projection on all its signed tangent generators. Such a
path cannot close. Across a chart join, the generators must first be
unfolded with the edge orientation.

`include_neighbors=True` adds each native cell against itself and
touching pairs. Shared sites are intrinsic and cannot witness a collision.
For touching cells the goal is injectivity, since a positive clearance
between arbitrarily close sites is impossible. If the chord test fails,
split in UV within `max_depth`. Disjoint descendants use the usual distance
test and can yield witnesses. A singular pole may keep the result
unresolved even on a physically smooth surface.

Each unresolved pair records a `reason`. For `interior` a single cell could not be proven injective. For `join` two touching cells could not be unfolded safely. For `separation` two disjoint regions could not be separated by the requested distance. Only the last category is eligible for a numerical witness.

Use `time_depth` with `include_neighbors=True` to bisect time before subdividing uncertain joins in space. Each visit counts against `max_pairs`. Restoring the relative magnitude of the endpoint tangent numerators matters when the cage rotates and changes size simultaneously.

For strongly skewed moving tangent fans, a bounded minimum-norm iteration proposes additional separating directions. Each proposal must have strictly positive lower support on every complete generator box. Failure to find a direction leaves the join undecided.

## Reuse a stationary obstacle

For repeated edits against the same obstacle, build `index = CollisionIndex(obstacle)` and pass `against=index`. The index uses the obstacle's local frame and stores only its root pieces and spatial tree. Adaptive subdivision remains query-local. Rebuild after any obstacle revision.

For a mesh fixture, `CollisionIndex(obstacle, charts=[2, 3])` indexes just those charts. `report.obstacle_charts` records the restricted scope. A clear result permits contact with omitted charts.

## Closest approach

Clearance uses Euclidean distance. For example, if the swept boxes are separated by 0.08 along each of two axes, their minimum distance already exceeds 0.1 even though neither single-axis gap does.

During a glancing pass the closest box corners can change with time. A candidate direction between the two boxes at the midpoint of the feasible interval yields another pair of whole-trajectory projection bounds. The midpoint distance alone cannot demonstrate separation.

`move.clearance(other)` brackets the minimum distance to another surface
or synchronized move over the entire drag. A priority queue explores
swept box pairs by increasing distance lower bound. `upper` is the best
measured distance. `witness` gives its sites and time, which need not be
unique. `gap` measures remaining uncertainty. If `max_pairs` stops the
search, queued lower bounds still count. With no measurement the upper
bound is infinite. Use a collision guard separately to enforce a clearance.

For a tighter bracket, increase `max_depth`. Each child inherits the parent's lower bound. The query can stop when the possible improvement fits `max_gap` in model units. Check `converged` independently of `truncated` since the depth limit alone can leave a wide gap.

For moving cells a convex combination of signed projected gaps is still a lower bound. Mixing an increasing gap and a decreasing gap to cancel their time slopes gives a constant bound over the drag. This preserves the known gap of two parallel planes traveling together even when their swept volumes overlap.

The same fixed directions used for collision clipping supply lower bounds on closest approach. This resolves parallel oblique planes without UV refinement. Curved regions can still benefit from splitting even when a closest sample is already accurate.

`move.clearance(index)` also accepts a reusable stationary `CollisionIndex`. The same revision, coordinate frame and selection rules apply. With an index covering a subset of a mesh, the returned gap covers only those charts.

`move.clearance()` covers disjoint native regions of one cage, using the same exclusions as the default self-contact query. Its value depends on the native partition. On a single cell or a chart with only touching sectors there can be no qualifying pair. In that case `empty` is true, both bounds are infinite and there is no witness.

## Numerical limits

These calculations use floating-point bounds with roundoff allowances. They are not formal interval proofs. Extreme scales can produce unresolved results or range errors. Choose tolerances in model units and verify the query scope before applying a guard.

Witness distances are evaluated from local endpoint differences before interpolating in time. At large coordinates the reported world positions can round together despite a positive measured separation. Replay uses the original segment between stored control rows. Creating a new scaled plan introduces another round of floating-point rounding.

## Reproducible checks

Run `python research/connected-cages/collisions.py --audit` from the
repository with the package installed. The rectangle oracle independently
partitions time at projected edge events and minimizes a quadratic on
each interval. It tests both sides of the true clearance across three
model scales, including oblique relative motion and common translation.

The best sample supplies a direction `witness.separation` from the first site to the second, computed before rounding to world coordinates. Project the complete coefficient boxes onto that axis and compare lower supports at both endpoints. This can confirm the measured upper bound without assuming the local solver found a global minimum.

A failed probe can also supply this candidate direction to a collision check. Only the subsequent projection bound can exclude a pair. With one probe per pair, all 60 analytical trials attained the target clearance bracket and measured the in-band approach. All 57 cases with a positive out-of-band test distance excluded that near miss. These results cover translating rectangles and do not establish convergence on general curved surfaces.

A second audit samples a weighted mixed triangle–quad cage under the cubic, regular and G2 corner rules. Each case combines an edge crease, a third nested handle and a short C0 chart knot. It checks box containment against separately scaled edits and places a small plane through a known interior-time position. These sampled checks are regression tests.

## Combining orientation and collision limits

`move.limit_collisions(against=fixture, motion_limits={"min_area_ratio": 0.5})`
checks both conditions on each candidate. The returned `motion` report
belongs to the selected prefix. `limited.apply()` revalidates both guards
before writing. Motion box budgets apply separately on each trial.

`first.limit_pair(second, first_motion_limits={}, second_motion_limits={"min_area_ratio": 0.5})`
applies default orientation checks to the first move and requires the
second to retain more than half of its initial signed projected area.
Omit either dictionary to skip that local check. `motion` and
`partner_motion` refer to the returned plans. `limited.clear` accounts
for the cross-surface check and both requested orientation checks.
`limited.apply()` enforces these together and accepts additional travel
and residual limits on either plan.
