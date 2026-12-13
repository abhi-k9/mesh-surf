# Following intersection curves through junctions

[Python example](../../README.md#follow-paths-through-intersection-junctions) · [Graph](../../mesh_surf/_graph.py) · [Starting and reconnecting arcs](../../mesh_surf/_junction.py) · [Tests](../../tests/test_graph.py) · [Reproduction script](graph.py)

A plane section of a saddle has one connected component, four arcs and two smooth paths. All three counts matter. A modeling tool might highlight the whole connected intersection, select one arc for editing or follow one curve through the crossing. The graph retains the connectivity and the local continuation choices separately.

![Two junctions split three straight paths into seven edges. A line crosses a circle twice, giving five edges in two paths. A figure eight has two loop edges and one smooth path.](graph.png)

Each plot uses graph samples on the unit square. The plane $z=0$ cuts a height field $z=f(u,v)$. Each gold marker is a branch point. With $x=u-0.5$ and $y=v-0.5$, the three fields are

- $(u-0.24)(u-0.63)(v-0.39)$
- $(x^2+y^2-0.32^2)(u-0.39)$
- $16x^2(x^2-0.36^2)+y^2$

The middle example has **three different edges between the same two nodes**. Two arcs go around the circle and one goes straight through its interior. The figure eight has **two edges whose ends all refer to the same node**. A table keyed only by pairs of node indices would lose information in both cases.

## What belongs to a node

An `IntersectionNode` stores a representative `Contact` in both parameter spaces. The incidence list `ends` distinguishes the start and finish of each edge using `EdgeEnd(edge, at_start)`. This makes a loop contribute two to the degree. An ordinary closed curve gets one artificial `closed` node. An isolated contact has degree zero. Recognized overlap areas stay in `singular.regions`.

To consolidate junctions, require matching world positions **and** compatible parameter addresses on both sheets. Enumerate equivalent coordinates at smooth chart boundaries. At a vertex, walk the incident faces across smooth edges. For a self query, allow the two sites to exchange roles. Coincident disconnected charts remain distinct. If one-sided tests disagree on the contact type or candidate lines, record an issue and leave the through connection open.

A single edge can have multiple spans. Each span retains the chart pair for every sample, including the endpoints. At a smooth join, the end of one span and start of the next can have different chart IDs and UVs. Keep both when constructing parameter curves. A crease can have a common node with two incident edges and no through connection.

## Recover the arcs

The [singular solver](singular.md) uses the difference of the two normal curvature forms to give two unoriented lines at an ordinary crossing. This follows the tangential intersection analysis in Patrikalakis, Maekawa and Cho, [§6.4.1](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node123.html). The graph needs to find the regular arc leaving on each side of each line.

1. **Predict.** For each signed unit direction $d$, solve $[X_u\ X_v]a=d$ and $[Y_s\ Y_t]b=d$ with scaled columns. Test whether the velocities enter the parameter domains. On a smooth seam try the available charts. A boundary can admit only three rays, two rays or fewer.
2. **Move off the singular point.** For junction $P$ and trial distance $h$, start from the predicted UVs and solve $X-Y=0$ with $d^\mathsf{T}((X+Y)/2-P)=h$. Limit the first prediction by the next knot, a sixteenth of the chart spans, the step cap and nearby junctions ahead on these sheets. Check that the chord and corrected tangent still point along the chosen ray. Narrow this test when the candidate lines are close.
3. **Verify the first chord.** The cross product of the normals at $P$ vanishes. Run the [regular chord checks](tracing.md) in reverse from the corrected sample, including a corrected midpoint. Halve the trial distance on failure. If no regular start survives, report the missing direction as an issue.
4. **Reconnect.** March from each unused start. Before an ordinary step, try nearby incoming starts with the same chart pair and compatible orientation, nearest first. Check the proposed chord, then independently predict from the approaching arc into the target's normal plane. Recheck both UV pairs scaled by the local tangent lengths. This reduces the risk of joining close parallel arcs. On arrival, append the already checked final chord and mark the incoming ray used.
5. **Look for other curves.** Run the regular contact search and trace any seed outside the spans already visited. A redundant polished seed at a quadratic touch can lose about half the floating-point digits in UV. Only the redundant seed check allows that additional uncertainty. Use `isolate=True` to look for [additional components](isolation.md) such as a disjoint circle in the same cell.
6. **Follow through a junction.** Pair opposite signed rays of the same line when both are available. Start walks at unpaired ends, then visit the remaining cycles. `paths()` lists each edge once. `path_spans(path)` yields each span in travel order, reversing both span and sample order when needed.

All geometry comes from the current splines. Temporary predictions, chord samples and connections leave the control layout unchanged. The graph is a snapshot. Recompute it after edits.

## Numerical checks

The script builds exact polynomial test fields from Bernstein products. The regression suite uses an independent collocation construction. With `max_step=0.08`, `chord_tolerance=0.0005` and `max_depth=6`, the untransformed results were as follows. Times are representative medians of three whole graph queries with one OpenBLAS thread on Python 3.12 and NumPy 2.3.5. The timing case uses $x^2(x^2-0.36^2)+y^2$ for the figure eight. The plot enlarges the lobes vertically by a factor of four.

| Section | Nodes | Edges | Edges per smooth path | Median |
| --- | ---: | ---: | --- | ---: |
| Saddle | 5 | 4 | 2, 2 | 42 ms |
| Two junctions | 8 | 7 | 2, 2, 3 | 188 ms |
| Figure eight | 1 | 2 | 2 | 318 ms |
| Line and circle | 4 | 5 | 2, 3 | 345 ms |

The audit applies common rotations, nonuniform scales and translations. Half of the 38 cases also use a projective denominator producing nonuniform weights. Some reverse the input order. All 38 recovered the expected node degrees and path lengths with no trace issues, unresolved pairs or truncation. The largest measured change in junction UV was $1.07\times10^{-15}$ or less. The largest paired position residual was below $9.8\times10^{-13}$. The audit checks travel direction at joins and visits each edge once.

### A bridge that cannot be resolved

Consider $f=(u-0.5)(u-0.5-g)(v-0.32)$. Along the horizontal edge between the two branch points the sine between normals is bounded above by $g^2/4$. The regular marcher needs a sine greater than $8\sqrt{\epsilon}$, about $1.19\times10^{-7}$ in double precision.

| Junction spacing $g$ | Expected edges | Returned edges | Trace issues | Undecided singular box pairs |
| --- | ---: | ---: | ---: | ---: |
| 0.003 | 7 | 7 | 0 | 32 |
| 0.0005 | 7 | 6 | 2 | 32 |

These runs use `tolerance=1e-11` and the default depth of five. At the smaller spacing the entire bridge lies below the direction threshold. All six exterior arcs survive. Each missing inward launch produces an issue. Even at the larger spacing the singular search cannot exclude other solutions in every box. A deeper search can cost substantially more and cannot repair an ill-conditioned direction.

## Limits and next step

Inspect `issues`, `search.unresolved`, `singular.unresolved` and both `truncated` flags. The searches have separate pair budgets. For matching independent copies the regular search considers only distinct parameter sites because the identical map is already represented by regions. Budget stops may leave partial or overlapping edges. A tangential line, a collapsed parameterization, conflicting one-sided curvature or an ambiguous chart vertex may prevent continuation. Sampled chords and successful discovery give no completeness guarantee.

For trimming, a smooth traversal and a boundary of a face serve different purposes. The figure eight makes the distinction visible. Its smooth traversal crosses itself, while the two bounded faces each have a simple loop. The next step is to order the incident ends around each sheet in its own UV orientation and walk face boundaries. Check winding, holes, seam transitions and unresolved ends before using those loops to select a side of the surface.

## Reproduce

Run at the repository root with the package installed. Only the plot requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/graph.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/graph.py --figure research/connected-cages/graph.png
```
