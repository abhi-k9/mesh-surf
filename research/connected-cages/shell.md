# Assembling an oriented triangle shell

A [synchronized pair](sync.md) gives both sides of a trim the same vertex IDs. Can those triangles be oriented consistently? Do they close, and does each vertex have a disk or half-disk neighborhood? These are three separate questions. The answers help distinguish an intentional opening from a broken join.

[Python examples](../../README.md#assemble-and-check-a-shell) · [Assembly](../../mesh_surf/_shell.py) · [Boundary matching](../../mesh_surf/_shell_join.py) · [Topology](../../mesh_surf/_shell_topology.py) · [Audit](shell.py)

![A closed torus, an open ring with orange rims and a figure-eight trim with a red marker at the nonmanifold vertex](shell.png)

The middle mesh has two free loops with opposite winding. The sheet on the right has a figure-eight cut. At the red dot the retained triangles above and below the crossing touch only at one vertex. Following an arbitrary outgoing edge here would invent a connection.

## What the assembler joins

`assemble_shell(*parts, joins=(), tolerance=1e-8)` accepts complete `TrimMesh` snapshots and successful `TrimSyncReport` objects. A pair contributes its two meshes in graph order. The resulting `ShellReport` keeps the input triangle rows in order, with per-corner UVs reordered to match the output triangles. Holding on to the chart, region and source per triangle lets an editor locate a defect on the original surfaces. Rebuild snapshots after an edit.

The assembler assigns one block of IDs per distinct vertex array. A synchronized pair shares a block. Two identical copies of an array start out disjoint. A distance search could incorrectly fuse the opposite sides of a thin wall.

For independent arrays, a join such as `((0, [7, 8, 9]), (1, [5, 3, 2]))` pairs vertex 7 with 5, 8 with 3 and 9 with 2. Both chains must follow edges used once on their own mesh. Repeat the first ID to include the closing segment of a loop. Each group takes the position of its lowest input ID. The actual maximum group diameter in model units is `max_join_gap`. This measures explicit identifications only. Keep the original synchronization report for the sampled gaps along curved seams.

Check the diameter over the **whole group**. If $A$ is within tolerance of $B$ and $B$ is within tolerance of $C$, the distance between $A$ and $C$ can still be twice the tolerance. Reject that group, any mismatched sampling count and any join that collapses two corners of a triangle to one ID. No resampling or averaging takes place. Use `vertex_maps` to follow a local ID through the renumbering.

For a single triangle table use `check_shell(vertices, triangles)`. It requires finite 3D coordinates and nonempty integer triples of distinct, in-range indices. Both entry points produce read-only arrays and leave the input unchanged. Only referenced vertices enter the component counts.

## Checking the neighborhoods and winding

1. Sort directed edge occurrences by their unordered pair of vertex IDs. A single occurrence is free. Connect all rows at each shared edge. More than two occurrences give `nonmanifold_edge`. Also check sorted triangle triples for `duplicate_face`, even if the duplicate is reversed.
2. At a shared edge, let $f_i$ mean that triangle $i$ needs reversing. Enforce $f_i \oplus f_j = 1$ for equal traversal directions and $0$ for opposite directions. Connect roots toward the smaller row index, carrying XOR along each link as paths shorten. Recheck **every** constraint after solving. A cycle with odd parity gives `orientation_conflict` on otherwise manifold topology. The Möbius band in the tests is one example.
3. Run a second connectivity check on triangle **corners**. At each endpoint of a shared edge connect the corresponding two corners. With one or two uses per edge, a single connected fan forms a path or a cycle. Multiple fans at a vertex give `disconnected_fan`. This also catches two closed tetrahedra sharing only a vertex. The defect belongs to both edge-connected components.
4. Keep the original winding on components with these topology or orientation issues. Report their free edges without guessing loops. On an orientable manifold every free boundary vertex has exactly one outgoing edge. Walk that permutation, starting each loop at its smallest ID. For $b$ loops, compute $\chi = V-E+F$ and genus $g=(2-b-\chi)/2$.

`ShellIssue.faces` contains global triangle rows and `vertices` contains assembled vertex IDs. Structural input errors raise exceptions. Reported defects leave the rest of the shell available for inspection. A valid sheet may have no issues and still have a boundary.

## Geometry and volume

Use the largest coordinate span of each triangle as a local scale. Flag `degenerate_face` when the largest absolute component of the scaled edge cross product is at most $64\epsilon$ in double precision. Computation uses canonical corner order so the decision is independent of winding. The manifold and genus fields still describe the indexed topology.

Open components preserve their first triangle's orientation. On a closed component without defects, translate the vertices by a point $o$ on the first triangle, scale them to unit maximum absolute coordinate and accumulate signed tetrahedra with `math.fsum`. In original units the sum is

$$
V = \frac{1}{6}\sum_{(a,b,c)} (a-o)\cdot\big((b-o)\times(c-o)\big).
$$

If the magnitude of the scaled determinant sum is at most $64\epsilon$ times the sum of the absolute triple products, its sign is unreliable. Report `indeterminate_volume` for this case or an unrepresentable result. Otherwise reverse the whole component if necessary to obtain positive volume. This is a numerical screen. Nested components are oriented independently.

## Measurements

**Capped bowl.** Intersect $z=1.75(\rho^2-r^2)$, centered at $(0.48,0.53)$ with $r=0.32$, with the plane $z=0$. Keep both disks. Integrating the depth gives $1.75\pi r^4/2=0.028824238260\ldots$. Use the same graph for all runs and set the synchronization gap tolerance to a quarter of the chord tolerance. Each shell has one component, no free edges and $\chi=2$.

| Chord tolerance | Triangles | Mesh volume | Relative error |
| ---: | ---: | ---: | ---: |
| 0.008 | 608 | 0.0280295983 | 2.75685% |
| 0.002 | 3,196 | 0.0286258406 | 0.68830% |
| 0.0005 | 18,516 | 0.0287752983 | 0.16979% |
| 0.000125 | 110,468 | 0.0288120165 | 0.04240% |

**Shuffled torus.** Sample $n$ equal angles around a circle of radius 2 and $n$ around its normal disk of radius 1. The polygonal section has area $n\sin(2\pi/n)/2$. Sweeping it between successive angular planes gives total polyhedral volume $(n\sin(2\pi/n))^2$, approaching the smooth volume $4\pi^2$. This reference separates summation errors from discretization errors.

Randomly permute the rows and independently reverse each triangle with probability one half. All 15 runs recovered the original winding exactly, reported genus one and agreed with the polyhedral formula within $10^{-12}$ relative error. Timings are median wall times over three calls to `check_shell`, including the input copies, on Python 3.12.14 and NumPy 2.3.5 with one OpenBLAS thread.

| Triangles | Mesh volume | Median time |
| ---: | ---: | ---: |
| 288 | 36.00000000 | 1.15 ms |
| 4,608 | 39.25344811 | 7.74 ms |
| 18,432 | 39.42207879 | 31.88 ms |
| 73,728 | 39.46432687 | 153.98 ms |
| 180,000 | 39.47264555 | 408.28 ms |

The topology pass sorts edge and face keys and uses flat arrays for connectivity. It avoids a dense face adjacency matrix. Explicit matching separately checks all pairs inside each declared vertex group, so cost grows quadratically in the size of a single group.

## Next step

`watertight` means every component is closed and passes the local checks above. A surface can still cross itself or overlap another component. Add a triangle bounding-box hierarchy and classify contacts, allowing exactly the shared vertex or edge where expected. Adjacent triangles can also overlap beyond that edge. Keep ambiguous near-coplanar cases visible. Test for interference before assigning containment, cavities or a solid volume.

## Reproduce

Run at the repository root with the package installed. Only the figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/shell.py --audit
python research/connected-cages/shell.py --figure research/connected-cages/shell.png
```
