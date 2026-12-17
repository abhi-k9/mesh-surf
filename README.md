# mesh-surf

Python and NumPy tools for editing approximating surface cages. Install from the repository root with `python -m pip install .` (Python 3.10+).

| Surface | Control cage | Editing and evaluation |
| --- | --- | --- |
| `SplineMesh` | Connected manifold quads and triangles, including closed cages | Experimental shared rational basis, shape-preserving insertion, tapered creases, chart-local knots and analytic derivatives |
| `SplinePanel` | One logically rectangular quad chart, with arbitrary 3D vertex positions | Flat LR B-spline basis, positive rational weights, exact local insertion, segment continuity, first and second derivatives, influence weights and hull queries |
| [`TrimmedSurface`](#evaluate-and-tessellate-a-trim) | Selected regions of a spline mesh or panel | Read-only view with native basis weights, differential queries, adaptive triangulation and [closest points](#project-points-onto-trimmed-splines) |
| `MeshSurface` | Oriented manifold triangles and quads, including closed meshes | Catmull–Clark subdivision, creases, first-level detail handles, points and normals |

## Edit a connected spline cage

`SplineMesh` is the experimental rational spline formulation for connected triangle and quad cages. Each control ID has **one influence function across the mesh**. A chart supplies two local coordinates for evaluating the same surface. The Bézier coefficients inside a chart are computed from the shared controls.

```python
import numpy as np
from mesh_surf import SplineMesh

mesh = SplineMesh(
    vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
    faces=[(0, 1, 2, 3), (1, 4, 2)],
    weights=[1, 0.8, 1.3, 0.75, 1],
)
quad = mesh.charts(0)[1]      # starts at vertex 1
tri = mesh.charts(1)[0]       # also starts at vertex 1
t = np.linspace(0, 1, 51)
before = mesh.point(quad, t, 0)
handle = mesh.insert_edge_point(1, 2)
np.testing.assert_allclose(mesh.point(quad, t, 0), before, atol=1e-14)
mesh.set_control_point(handle, mesh.control_points[handle] + [0, 0, 0.05])
np.testing.assert_allclose(mesh.normal(quad, t, 0), mesh.normal(tri, 0, t), atol=1e-12)

fold = mesh.set_crease(1, 2)  # grants freedom to separate the normals
mesh.set_control_point(fold, mesh.control_points[fold] + [0, 0, 0.2])
np.testing.assert_allclose(mesh.point(quad, t, 0), mesh.point(tri, 0, t), atol=1e-14)
print(mesh.normal(quad, 1, 0), mesh.normal(tri, 0, 1))
print(mesh.crease_removal_bound(1, 2))
```

On a quad-only cage, `charts(face)` returns one unit square. Its corners follow the input winding from (0,0) through (1,0), (1,1), (0,1). If **any** triangle is present, every input face uses a square per corner in input order. These run from the original vertex to the outgoing edge midpoint, face center and incoming edge midpoint. The conversion happens once. Inserting a handle leaves all chart IDs and coordinates stable.

| Task | Method and limits |
| --- | --- |
| Evaluate | `point(chart,u,v)`, `normal(...)` and `derivatives(...)` accept broadcastable arrays. The five analytic partials use chart coordinates. At interior knots `side="-+"` takes the lower u and upper v side. Select a chart on the desired side of a cage crease. |
| Edit the cage | `control_points` and `weights` give snapshots by ID. Use `set_control_point` and `set_weight` with positive weights. `basis(chart,u,v)` returns rational influence at one site. `control_charts(id)` lists incident charts, `control_windows(id)` gives a finer UV cover and `chart_hull(chart)` returns points bounding the chart by their convex hull. |
| Add one handle | `insert_vertex_point(i)`, `insert_edge_point(i,j)` and `insert_face_point(f)` preserve the current surface. Repeat at the same site to shrink the radius by four per insertion. Only two of these added handles can contribute at once at that site. |
| Change a cage join | `set_crease(i,j)` adds one shared, tapered C⁰ mode. Moving it can separate the normals. `set_crease(i,j,False,tolerance=...)` retires it if the conservative position bound fits the model-space tolerance. The default is zero. Boundary edges are one-sided. |

### Insert a short knot line inside a chart

```python
edit = mesh.insert_segment(tri, "u", 0.53125, 0.375, 0.625, continuity=2)
influence = mesh.basis(tri, 0.54, 0.5)
control = max(edit.created, key=lambda k: influence.get(k, 0))
mesh.set_control_point(control, mesh.control_points[control] + [0, 0, 0.02])
jet = mesh.derivatives(tri, 0.54, 0.5)
print(jet.du, jet.dv, jet.duv)
```

The first segment activates a flat locally refined (LR) cubic basis in $[0.25,0.75]^2$. It expands a central handle into 25 controls and this particular split adds one more. On a quad-only cage an existing single face handle transfers exactly and appears in `edit.retired`. Choose segment editing before inserting a second nested handle at the same center. In a mixed cage, chart centers are distinct from original face centers. Segment endpoints must lie on transverse lines, initially spaced by 1/16. Set `continuity` to 2, 1 or 0 to select the detail's knot multiplicity. Use `insert_segment` for insertion only. To smooth an active line, use `plan_segment` and inspect `deviation_bound` in model units before calling `apply(tolerance=...)`. The shortcut `edit_segment` does both. The default tolerance accepts roundoff only. Positive weights and a nested, admissible detail space are required. The bound covers positions across the chart. Tangents and curvature can change.

Repeated point, normal and derivative calls [reuse local corrections](research/connected-cages/chart_batches.md#reusing-current-corrections). A change to a local control invalidates only its affected cells. Changing a base control used by the whole chart can invalidate all its corrections. Storage grows with the cells and derivative orders queried on the current layout.

**Current scope.** Use consistently wound manifold cages with one or two incident faces per boundary vertex and at least three per interior vertex. See the [connected-cage construction and insertion checks](research/connected-cages/README.md).

Use `plan = mesh.plan_segment(chart, "u", 0.53125, 0.375, 0.625)` to preview an insertion. Inspect `plan.created`, `plan.retired` and `plan.actual` before `plan.apply()`. An intervening cage edit makes the plan stale. The original `insert_segment` applies the same plan immediately.

`mesh.chart_segments(chart)` lists internal compact detail knots, including the initial grid. `axis` is 0 for u or 1 for v. Inside each span the cubic detail allows continuity order `3 - multiplicity`. `mesh.chart_knots(chart)` maps each active compact handle ID to its two local knot vectors. Both snapshots are empty before activation. They describe the added detail, so a smoother detail cannot raise the continuity of the underlying cage.

For cursor placement use `mesh.plan_insertion(chart, u, v, axis="u")` inside the open central half of the chart. It searches short simple segments first, preferring a centered span for ties. Compare `requested` with `actual` to see the extension needed by the cubic basis. Choose the other axis or edit multiplicity on an existing knot.

Use `mesh.edit_segment(chart, axis, value, start, end, continuity=3)` to remove an added line. The original simple knots define the compact profile and must remain. Adjacent cells must match and transverse segments must retain support. Use separate requests to raise and lower multiplicity on adjacent spans.

`mesh.plan_chart_collapse(chart)` previews replacing the whole active compact grid with one central handle. Its `requested` and `actual` lines are `None`. The same position tolerance applies. Reinsert a segment to expand this handle again.

### Drag a surface point

```python
from mesh_surf import plan_point_move

site = (tri, 0.54, 0.5)
target = mesh.point(*site) + 0.01 * mesh.normal(*site)
move = plan_point_move(mesh, site, target, controls=mesh.chart_knots(tri))
print(move.deviation_bound, move.motions)
move.apply()
np.testing.assert_allclose(mesh.point(*site), target, atol=1e-13)
```

Use `(u,v)` for a panel. With fixed weights, the minimum sum of squared control movements is obtained by moving each available control in proportion to its rational basis value. By default all influencing controls are available, including any shared with adjacent charts. To keep a move local, supply active control IDs. The largest control displacement bounds position change anywhere on the surface. The plan expires on any intervening edit.

Set `relative=True` to supply an XYZ displacement directly. This preserves offsets smaller than one floating-point step in a large world coordinate when the local controls can resolve them. `move.residual` reports the norm of the missed displacement predicted from the actual rounded control changes. A world-space point query can still round away that detail.

`plan_point_moves(surface, sites, targets, relative=True)` solves simultaneous constraints, including across chart seams. Give pinned samples a zero offset. Redundant constraints may share one degree of freedom. Inspect `rank` and the maximum `residual` across sites. Incompatible requests raise `RefinementError`.

A weakly influencing control may need to travel much farther than the requested point. Use `move.apply(max_motion=..., max_residual=...)` to cap control travel and missed target distance independently in model units. Either limit can be omitted. A rejected plan leaves the cage unchanged.

Both planners take `stiffness={control_id: cost, ...}`. A positive finite cost multiplies the squared travel of that control. Unlisted controls have cost 1. Use higher costs to favor local detail over shared cage vertices, or exclude IDs with `controls` to lock them completely.

For repeated previews at fixed sites, create `editor = PointEditor(surface, sites, controls=..., stiffness=...)` once. Each `editor.plan(targets, relative=True)` reuses the basis rows and component inverses from the starting cage. Apply one preview at the end of the drag. Rebuild after any edit.

Call `move.offset_at(chart, u, v)` or `move.offset_at(u, v)` on a panel to inspect the predicted XYZ displacement at another site before applying the move. This uses the fixed rational basis and rounded control changes, including any motion transmitted by shared controls.

Use `editor.plan_normal(distances, side="++")` for a signed distance along each starting unit normal. A zero distance pins the site without evaluating its normal. At an interior knot choose the desired one-sided derivative. At a cage crease select the chart on the desired side.

`move.deviation_bound` is the largest control displacement. For a tighter limit on surface motion, call `move.position_bound()` or pass `max_deviation` to `apply`. This checks the cells of affected compact grids when only their handles move. For panels it uses the positive rational Bézier hull of the displacement on incident cells. For other cage edits, it bounds the combined displacement on native cells overlapping the edit windows, including any changes to detail reference blends. These limits cover position only.

The [direct editing study](research/connected-cages/drag.md) compares the prepared solver with a separate least-squares solve and measures the response between pins.

### Check a proposed drag

Use `surface.control_windows(id)` to highlight the regions a handle can change before planning a move. Each `MoveWindow` has a `chart` (None on a panel) and closed `bounds` in native coordinates `(u0, u1, v0, v1)`. The rectangles conservatively enclose the basis support. Use `basis` for the actual influence at a point. Query again after refinement or changing creases.

Call `move.affected_windows()` for the combined footprint of a proposed move. It skips unchanged controls, counts shared interiors once and returns an empty tuple for a no-op.

Use `move.point`, `move.normal` and `move.offset` with the same scalar or
broadcast coordinates as the surface. For small offsets on models far from
the world origin, `move.offset` evaluates the displacement field directly.
A preview reuses its own geometry caches. Each scaled trial gets fresh ones.
`move.diagnostics` checks individual samples and `move.check_region` checks
one panel or mesh chart at the endpoint. Use `check_motion` for the path.

Inspect `move.frame(*site, side="++")` to evaluate the proposed position, tangents and oriented normal, including at arrays of parameters. The preview keeps the original cage and its cached geometry intact.

`move.normal_rotation(*site)` compares endpoint normals in radians at the supplied sites. See [checking a control drag](research/connected-cages/motion.md) for interpretation at creases and singularities.

A drag can double one length and halve another while preserving area.
Call `move.deformation(*site, fraction=0.5)` to inspect the midpoint or
omit the fraction for the endpoint. `min_stretch` and `max_stretch` are
physical length ratios, independent of UV speed. Their product gives
`area_ratio` and their quotient gives `anisotropy`. The 3 × 3 `gradient`
transports initial tangent vectors and annihilates the starting normal.
`green_strain` is the Green–Lagrange strain tensor on that plane.
`stretch(xyz)` uses the tangential projection of a model direction.
`sites.deformation(d)` offers the same measures for ideal group moves.
At a cubic pole, explicitly requested limiting spokes describe one frame.

Use `check = move.check_motion()` to enclose the full drag over affected cells. `area_lower` bounds the signed projected area ratio from below. A clear check establishes positive projected area and bounds normal rotation by `angle_upper` radians. An inconclusive check can reflect wide numerical intervals or a singular initial parametrization. These local tests cannot exclude distant self-intersections.

To check a common translation, create a preview with
`move = field.plan_translation(xyz)` from a nonempty `InfluenceField`.
Call `report = move.check_motion(keep_regions=True, max_depth=3)`.
Each leaf in `report.regions` encloses the whole drag in its UV rectangle.
`report.regions_at(*site)` includes all incident leaves at a shared knot.
Outside the affected cover it returns an empty tuple. On a mesh, supply
the chart before u and v. Set `min_depth` up to `max_depth` to request
extra splits for display. The box budget can limit their resolution.
Unexamined windows carry infinite bounds. Use `move.apply(guard=report)`
only when the check clears. Rebuild the field after committing.

The upper bound `area_upper` on each leaf and on the full report limits
the **unsigned** area ratio over the drag. For example, a unit square
lifted into the plane z = u keeps projected ratio 1 while its actual
area grows by a factor of √2. A positive `area_lower` also bounds the
unsigned ratio from below. Infinite bounds indicate unresolved geometry.
Panel checks use the incident cell directly, even at repeated knots.
For degrees up to five in each axis the checker can also restrict the
rational normal polynomial to a subrectangle to tighten a loose bound.
Higher degrees use derivative intervals without building product nets.
These are numerical enclosures with roundoff margins.

Pass `max_area_ratio=1.1` to `check_motion` or `limit_motion` to cap area
growth at ten percent. A finite cap must be at least 1 because the
starting surface is included. With `max_probes` enabled, a witness with
reason `"growth"` records a measured violation. Replay it with
`move.area_ratio(*site, fraction=w.fraction, side=w.side)` using the
witness chart and UV, and `allow_poles=True` for a limiting frame.
This fraction uses the straight path between the stored endpoints.
Creating a new scaled plan can introduce another rounding step.

To constrain material lengths, pass `min_stretch=0.9` and
`max_stretch=1.1` for a ten percent tolerance in every tangent
direction throughout the drag. Either option enables interval length
checks and populates `stretch_lower` and `stretch_upper` on the report
and retained leaves. With no length or anisotropy limit, nonempty moves return the
trivial interval from zero to infinity for length. To limit the ratio of largest to smallest principal stretch, use
`max_anisotropy=2.0`. This also enables the length checks.
`anisotropy_upper` combines per-leaf bounds with a time-dependent
estimate when coefficient data are available. This can distinguish a
uniform scale change from directional distortion. The check may still
be conservative within a single rectangle.
A probe reporting `"anisotropy"` measures both stretches at one site
and fraction. A degenerate initial frame may still leave a stretch bound unresolved.
Probe reasons `"compression"` and `"stretch"` identify actual sampled
violations. A missing witness gives no assurance of passing.

Use `check.status` to distinguish `"clear"`, `"violation"` (a measured
witness) and `"unresolved"`. Only clear checks authorize a guarded edit.
`check.reasons()` lists limits the bounds could not establish.
`check.issue_counts()` counts leaves by reason. One leaf can count toward
several limits. If the initial windows exceed `max_boxes`, the reason
is `"unexamined"`. A skipped optional refinement can still leave a clear check.

`check.issues_at(*site)` includes both sides of a knot without requiring
`keep_regions=True`. Pass any returned leaf to `check.reasons(leaf)`.
For a witness `w`, use `w.site`, `w.side` and `w.fraction` to repeat the
measurement. `check.witness_region` selects the corresponding side of a knot.
`check.probes_checked` counts sampled sites, including undefined frames.

For a cubic mesh, `move.check_motion(allow_poles=True)` permits the built-in zero partials at a pole while checking orientation and rotation throughout the incident sectors. The projected area ratio applies away from the pole. `move.fold_sample(*site, allow_poles=True)` at the pole measures the ratio of the leading spoke frames. Different approach paths can have different area ratios. Check the whole drag before committing.

With `allow_poles=True`, stretch checks can also use a matrix of
Bernstein coefficients on each polynomial span. Its norm bounds the
change of a unit surface tangent over the punctured region, including
approaches along the boundary. Both fields must have the exact repeated
corner block. A nonpositive or unresolved normal projection leaves
this fallback unavailable. Use `split_profiles=True` around nested
handles to isolate their polynomial spans. The [pole stretch study](research/connected-cages/pole_stretch.md)
derives the bounds and includes a reproducible weighted triangle example.

On a cage with local handles, `split_profiles=True` starts motion checks at active profile knots. The initial spans count toward `max_boxes`. Further subdivision uses `max_depth`. Inspect `profile_boxes_added` for the extra initial work and `profile_windows_skipped` for windows whose replacement covers exceeded the budget. A skipped window still gets checked as a whole. See the [nested edit audit](research/connected-cages/nested.md).

Create `MotionIndex(surface)` to reuse starting derivative nets when the
affected cells stay the same. A second check of the same plan also
reuses its displacement nets and up to 256 recent polynomial bounds.
Set `coefficient_capacity=0` on the index to disable bound reuse.
Each check recomputes the intervals and applies its own limits. Cached
boxes count against the same allowance so a previous check cannot change
the result. Inspect `coefficient_count` for stored entries and
`coefficient_hits` for cumulative reuse on the current trial.
Use `motion_index=` in `check_motion`, `limit_motion`, or the motion options
of a collision search. The index retains one source partition and one
trial field. Inspect `cell_count` or call `clear()` to release the fields.
Like a collision index, it expires on any edit.

Use `max_coefficient_boxes` to cap expensive polynomial work per check.
Zero keeps the interval tests and any requested probes. The default is
unlimited within `max_boxes`. Each eligible rectangle counts once per
attempt, including extraction that cannot produce a single polynomial.
Inspect `coefficient_boxes` and `coefficient_boxes_skipped` on the report.
Skipping a fallback leaves the current bounds in force. The separate
`budget_exhausted` flag describes spatial work.

`total_coefficient_boxes` on `limit_motion`, `limit_collisions` or
`limit_pair` shares the allowance across all trials and moving cages.
After it runs out, the search can still find a prefix with cheaper tests.
Search results report cumulative `coefficient_boxes`.

For a tighter estimate on a passing drag, use `move.check_motion(tighten=True)`. This spends more computation per box on analytic bounds even after the design limits are met. By default, only unconfirmed boxes trigger subdivision. The angular limit is still measured in radians.

Pass `guard=check` to `move.apply` to require a clear result for exactly this preview. Use `max_depth` and `max_boxes` in the check to refine uncertain regions, and `max_probes` to seek a reproducible `witness`. A failed guard leaves the cage untouched. Guarding is optional.

`limited = move.limit_motion(max_angle=0.15, min_area_ratio=0.75, max_depth=2, steps=8)` first checks the full drag and then bisects if needed. Inspect `limited.fraction` before `limited.apply()`. Zero leaves the original cage in place. The nearest longer rejected fraction can reflect numerical uncertainty. The search finds a confirmed prefix and makes no optimality claim. The box budget applies per trial.

### Preserve local shape while editing

This preview moves the point along its normal, locks both tangents and all three second partials, and checks the full motion. The chosen handles belong to the compact chart grid.

```python
from mesh_surf import SiteEditor

local = SiteEditor(mesh, site, order=2, controls=mesh.chart_knots(tri))
proposed = local.plan_offset(0.0001 * mesh.normal(*site))
check = proposed.check_motion(max_angle=0.15, min_area_ratio=0.75, max_depth=3)
np.testing.assert_allclose(
    proposed.shape_operator(*site), mesh.shape_operator(*site), atol=1e-10
)
if check.clear:
    proposed.apply(guard=check, max_residual=1e-10)
else:
    print(check.issues[:1])
```

Use `local.plan_normal(direction)` to aim the frame or `local.plan_principal(k1, k2, direction=axis)` to set the principal curvatures. Rebuild the editor after committing an edit. The [mixed-cage study](research/connected-cages/jet_editor.md) compares the effects of tangent locks, curvature locks and a neighboring pin.

### Inspect control influences

`InfluenceField` sums the rational basis functions of selected controls.
Each ID counts once. A value of 0.25 means the sample receives one
quarter of a common translation applied to those controls. This example
uses the edited mesh and control ID from the first section.

```python
from mesh_surf import InfluenceField
import numpy as np

field = InfluenceField(mesh, [control])
u, v = np.mgrid[0:1:33j, 0:1:33j]
response = field.value(tri, u, v)
assert response.min() >= -1e-12 and response.max() <= 1 + 1e-12
assert field.windows() == mesh.control_windows(control)
```

`field.derivatives` gives the scalar value and five native partials.
`field.gradient` returns the physical tangent gradient in inverse model
units. `field.normal_jacobian` maps a common XYZ shift to the first-order
normal change. For the last two queries, use `allow_poles=True` to
use the oriented limiting spokes at cubic poles. Choose `side` at knots.
Omit the chart argument on a panel. Rebuild after editing the surface.

See the [worked selection example, derivation and timings](research/connected-cages/translations.md).

For repeated trials on one grid, prepare
`sites = field.translation_sites(*site)`. The grid is fixed until you
rebuild it. `sites.response(d)`, `sites.offset(d)` and
`sites.normal_change(d)` accept one XYZ displacement or an array ending
in three components. Candidate axes precede site axes. For example, 8
translations at a 12 × 9 grid give normals of shape `(8, 12, 9, 3)`.
`normal_change` is the first variation at the starting surface.
`sites.iter_responses(vectors, batch_size=8)` streams batches of XYZ
triples. Rebuild after editing. These previews describe sampled sites.

Use `sites.extrema(d)` to inspect the entire segment at each sampled
site. The minimum unsigned area can occur between endpoints. Its
fraction is zero for a constant area. A collapse can lead to an
apparently regular reversed endpoint. At a collapse or an unresolved
minimum, `max_angle` is infinite. The sampled maxima and minima do
not cover the UV gaps between sites.

To explore possible directions, use `sites.limits(d, max_angle=0.2,
min_area_ratio=0.8, max_area_ratio=1.1)`. Each site returns a boundary
fraction and a reason. The projected area floor is strict. A boundary
may itself be singular. `sites.limiting_fraction(d, **limits)` takes the
minimum over the grid, separately for each candidate translation.

For a single translation, `sites.limit_motion(d, **limits)` uses the
sampled boundary to suggest the first shorter trial if the full move
fails. Each accepted trial passes the whole-region check on its own
rounded controls. The returned fraction is relative to the full plan.
Use `limited.apply()` on the returned result to commit its guarded move.

For fitting, `sites.area_gradient(d)` and `sites.normal_jacobian(d)`
differentiate the endpoint area ratio and normal with respect to the
shared translation in model units. `sites.area_hessian(d)` returns a
symmetric 3 × 3 matrix per site. A singular endpoint has no unit normal.

For a finite common translation, `field.translation_response(*site, translation=xyz)`
gives the proposed normal, angle in radians, area ratio and signed
projected area ratio at the supplied sites. The scaled area vector is
`(1 + g·d)n − (n·d)g`, where `g` is the physical influence gradient,
`n` is the original unit normal and `d` is the XYZ translation.
The projected ratio varies linearly from 1 to its endpoint value.
At cubic poles `allow_poles=True` selects the limiting spoke frame.
For tiny nonzero offsets, [scaled directions](research/connected-cages/pole_stretch.md#sampling-close-to-a-corner)
can keep a normal and relative deformation defined when a native partial rounds to zero.
An unresolved endpoint raises `ValueError`. These samples describe the
ideal displacement before control rounding. For a whole-drag guard,
check the actual plan with `move.check_motion()`.

`panel.basis_derivatives(u, v, side="++")` returns a `BasisDerivatives` tuple per active control ID with `value`, `du`, `dv`, `duu`, `duv` and `dvv`. A control with zero influence on position can still contribute to a tangent or curvature.

For a connected cage call `mesh.basis_derivatives(chart, u, v, side="++")`. The rows include shared controls, nested profiles, creases and locally refined chart handles. At an irregular cubic pole the native tangent rows vanish, even when a limiting normal exists.

`TrimmedSurface.basis_derivatives` uses the same source coordinates and rejects samples outside the retained regions. At a trim boundary the chosen derivatives follow the source chart, without differentiating the trim curve itself.

Use `normal_jacobian(surface, *site)` to estimate how moving each control will turn the normal. Each matrix acts on an XYZ displacement column. `normal_weight_derivatives(surface, *site)` gives an XYZ vector per unit change in the logarithm of a weight with control positions fixed. Both accept `allow_poles=True` to differentiate the limiting normal at a cubic pole. At very small nonzero corner offsets, the normal sensitivities use the same scaled basis and geometry directions as the motion preview. See [local control sensitivities](research/connected-cages/basis.md).

Use [JetEditor](research/connected-cages/jet_editor.md) to pin positions, tangents and second partials together, or give them independent targets.

For direct cage edits, `plan_control_moves(surface, {control_id: xyz, ...})` previews several control positions together with fixed weights. Set `relative=True` for displacements. Other handles remain fixed. The same derivative previews, motion guard and fractional search work before committing this batch.

### Check for collisions during a drag

`move.check_collisions()` checks for self-contact throughout a straight control move. By default it compares disjoint native regions. A single cell against itself and neighboring cells that share a parameter or seam site are excluded. Set `include_neighbors=True` for additional injectivity checks on those regions. Singular parametrizations may leave those checks unresolved.

For a fixture, pass `against=fixture` to check the moving cage against a separate stationary panel or mesh. This example moves a sheet toward a parallel fixture and limits the motion to keep a gap of more than 0.1 model units.

```python
from mesh_surf import CollisionIndex, SplinePanel, plan_control_moves

def sheet(height):
    return SplinePanel([[[i, j, height] for j in range(2)] for i in range(2)], degree=1)

part = sheet(0)
fixture = CollisionIndex(sheet(1))
drag = plan_control_moves(part, {i: [0, 0, 2] for i in part.control_points}, relative=True)
crossing = drag.check_collisions(against=fixture, max_probes=1)
print(crossing.earliest_witness.fraction)  # 0.5

limited_drag = drag.limit_collisions(against=fixture, tolerance=0.1, steps=12)
assert 0.449 < limited_drag.fraction < 0.45
distance = limited_drag.move.clearance(fixture)
assert distance.lower > 0.1
limited_drag.apply(guard=limited_drag.move.check_motion())
```

For repeated previews on a previously checked surface, build
`snapshot = CollisionIndex(part)` once. Supply `affected_only=True, self_index=snapshot`
to `move.check_collisions` or `move.limit_collisions`. Each trial compares moving
cells with each other and with stationary geometry. It skips fixed pairs.
Use a complete index for self-contact and rebuild after committing any edit.
A chart subset is useful as an external fixture via `against`.

See [repeated local edits](research/connected-cages/drags.md) for a
preview loop, measured costs and the lifetime of each index.

When collision checks require repeated bisection trials, the search can
prepare its own stationary index for those trials. An explicit index also
works across separate drags on the same revision. A different tree can
visit candidates in a different order. With a pair or probe cap, compare
`clear`, `truncated` and the verified fraction before committing.

A collision check is clear only when it has no measured contacts, unresolved pairs or budget stop. Pass `collision_guard=check` to `move.apply()` to require a current, clear result. Pass a list of checks to combine self-contact and fixture requirements. The independent `guard` argument checks local orientation and normal turn.

To search for a shorter drag that passes both checks, pass `motion_limits` to `move.limit_collisions`. For a pair, `first.limit_pair(second, first_motion_limits=..., second_motion_limits=...)` checks each selected surface independently. `total_boxes` limits motion work across all trials and both surfaces. `total_pairs` limits collision work separately. Inspect `boxes_checked`, `pairs_checked`, `budget_exhausted` and `fraction`. A clear result can have fraction zero. `result.apply()` uses the guards for the returned plans.

| Editing question | Query |
| --- | --- |
| Which charts need a redraw? | `move.affected_charts()` returns mesh chart IDs. Use `affected_windows()` for native rectangles. |
| Where can the surface travel? | `move.swept_bounds()` returns world boxes over the entire drag. |
| How close do two moving parts get? | `first.clearance(second)` gives lower and measured upper bounds. |
| Can two planned edits run together? | `first.check_pair(second)` checks equal drag fractions. |
| How much can both parts move? | `first.limit_pair(second)` returns two plans at a common fraction. |

For incremental redraw use `move.swept_bounds(affected_only=True, interval=(0.25, 0.5))`.
The interval selects fractions of the same straight drag. A single time is
valid. Optional `depth` quarters each splittable UV cell per level. Exceeding
`max_boxes` raises `RefinementError` before returning a partial cover.
A full `self_index` can supply starting geometry for a local redraw.
Use `snapshot.bounds()` for the original indexed world boxes.

A stationary index can also narrow a pick or a section to candidate
UV cells. These queries return world boxes. Confirm surface contact
separately. An optional `max_candidates` cap raises `RefinementError` on overflow.

```python
snapshot = CollisionIndex(part)
section = snapshot.plane_candidates([1, 0, 0], -0.5)
pick = snapshot.segment_candidates([0.5, 0.5, -1], [0.5, 0.5, 2])
near = snapshot.sphere_candidates([0.5, 0.5, 1], 0.2)
selection = snapshot.box_candidates([0, 0, 0], [1, 1, 2])
assert section and pick and near and selection
```

Use `move.clearance(affected_only=True, self_index=snapshot)` to measure
the closest approach of disjoint native cells when at least one moves.
Omit the index for a single query. With a fixture or a second move,
`affected_only` restricts just the first surface. A local result says
nothing about skipped pairs. For a design gap `d`, `result.above(d)`
uses the lower bound and `result.within(d)` uses an evaluated witness.
If both are false, the comparison is unresolved. An empty scope has
infinite clearance and no witness.

See [continuous collision checks](research/connected-cages/collisions.md) for tolerances, refinement controls, work limits and the numerical tests.

### Evaluate a point, tangents and normal together

Call `frame(chart, u, v)` on a connected mesh or `frame(u, v)` on a panel. Trimmed views accept the same arguments as their source. The returned `SurfaceFrame` holds four XYZ arrays with the broadcast shape of the parameters.

```python
frame = mesh.frame(tri, np.linspace(0.3, 0.7, 9), 0.5, side="++")
assert frame.point.shape == frame.du.shape == frame.dv.shape == (9, 3)
np.testing.assert_allclose(np.linalg.norm(frame.normal, axis=-1), 1.0)
```

`du` and `dv` retain their native lengths and angle. They can both vanish at an irregular cubic corner where a limiting normal exists. An undefined normal raises `ValueError` as in `normal()`. Use `derivatives()` for second partials. [Timing and corner checks](research/connected-cages/frames.md)

### Edit the tangent plane at a cubic pole

`mesh.poles` groups the chart addresses of each built-in singularity. The `kind` is `"vertex"` for a cage vertex and `"face"` for a triangle center. The `index` points into the input vertices or faces. `valence` counts the incident sites. Regularized corner rules return an empty tuple.

`tangent_frame` works on meshes, panels, trims and control move previews. Its `tangent_u` and `tangent_v` match the native partials except where `at_pole` is true. There the vectors are `(1−2u) S_uu` and `(1−2v) S_vv`. Their cross product gives the limiting normal direction. Keep using the native partials for area integration. Curvature can diverge at a cubic pole.

```python
import numpy as np
from mesh_surf import SiteEditor, SplineMesh, normal_cone

cage = SplineMesh(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0), (2, 0, 0.7)],
    [(0, 1, 2, 3), (1, 4, 2)],
    weights=[1, 0.8, 1.3, 0.75, 1],
)
pole, = cage.poles
anchor = pole.sites[0]
start = cage.tangent_frame(*anchor)
assert start.at_pole and pole.valence == 3
aim = start.normal + [0, 0.01, 0]
aim /= np.linalg.norm(aim)
move = SiteEditor(cage, anchor, allow_poles=True).plan_normal(aim)
for address in pole.sites:
    proposed = move.tangent_frame(*address)
    np.testing.assert_allclose(proposed.point, start.point, atol=1e-12)
    np.testing.assert_allclose(proposed.normal, aim, atol=1e-12)
motion = move.check_motion(allow_poles=True, max_depth=1)
contacts = move.check_collisions(include_neighbors=True, max_depth=1)
assert motion.clear and contacts.clear
move.apply(guard=motion, collision_guard=contacts)
cone = normal_cone(cage, chart=anchor[0], allow_poles=True)
assert cone.bounded and cone.contains_pole and not cone.regular
```

The first-order editor holds the position fixed and rotates both vectors together. With `JetEditor`, use `JetConstraint(anchor, "tangent_u")` or `"tangent_v"` to pin one vector alongside other constraints. Native `"du"` and `"dv"` still select the actual derivatives. See the [derivation and weighted fan tests](research/connected-cages/poles.md).

### Move a nested handle with both guards

This example continues with `cage` above. Insert two handles at the same triangle center. Only the innermost handle moves. The contact tolerance is in model units and the turn limit is in radians.

```python
from mesh_surf import plan_control_moves

outer = cage.insert_face_point(pole.index)
inner = cage.insert_face_point(pole.index)
footprint = cage.control_windows(inner)
assert len(footprint) == 3
assert all(w.bounds == (15 / 16, 1, 15 / 16, 1) for w in footprint)
drag = plan_control_moves(cage, {inner: [0, 0, 1e-6]}, relative=True)
assert drag.affected_windows() == footprint
checked = drag.limit_collisions(
    include_neighbors=True,
    affected_only=True,
    tolerance=1e-8,
    total_pairs=5000,
    total_boxes=1500,
    motion_limits={
        "allow_poles": True,
        "split_profiles": True,
        "min_area_ratio": 0.95,
        "max_angle": 0.05,
    },
)
assert checked.clear and checked.fraction > 0
assert checked.motion.covers(checked.move)
checked.apply()
```

`affected_only=True` assumes the rest of the surface was already checked. Choose the contact tolerance for the model. Near a cubic pole the physical spacing between disjoint parameter cells can be much smaller than their UV spacing.

### Choose an irregular corner rule and measure curvature

Choose the rule when you build a `SplineMesh`. All three use the same control IDs and chart coordinates. Changing rules can change the starting shape. Inserting a handle then preserves the chosen surface.

| `corner_rule` | Behavior near an irregular interior vertex |
| --- | --- |
| `"cubic"` (default) | Keeps the original bicubic shape. The first derivatives vanish at this vertex. A limiting normal can exist even when curvature diverges. |
| `"regular"` | Quintic sectors share a tangent plane (G¹). Curvature can jump across an edge. |
| `"g2"` | Degree-nine sectors also match normal curvature in every tangent direction (G²). Use this for curvature-sensitive work. The larger polynomial nets cost more to store and evaluate. |

The G² rule keeps ordinary cells bicubic. It assumes a nondegenerate tangent plane and smooth joins. Creases and lower-continuity knot lines still allow intentional breaks. In this example two charts follow the same edge from vertex 0 toward vertex 2.

```python
import numpy as np
from mesh_surf import SplineMesh

rounded = SplineMesh(
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
    weights=[1, 0.8, 1.2, 1.1],
    corner_rule="g2",
)
chart = rounded.charts(0)[0]
other = rounded.charts(2)[0]
t = np.linspace(0, 1, 51)
np.testing.assert_allclose(
    rounded.shape_operator(chart, t, 0),
    rounded.shape_operator(other, 0, t),
    atol=1e-11, rtol=0,
)
k = rounded.principal_curvatures(chart, [0, 0.05, 0.1], 0)
print(k)  # three pairs of signed principal curvatures
control = rounded.insert_vertex_point(0)
np.testing.assert_allclose(rounded.principal_curvatures(chart, 0, 0), k[0], atol=1e-11)
```

`principal_curvatures` returns an ascending pair per sample in inverse model units. Positive means bending toward the oriented normal. `shape_operator` returns a symmetric 3×3 matrix in model coordinates. For a unit tangent `d` and one matrix `S`, `d @ S @ d` is the signed normal curvature in that direction. This lets you compare charts even when their parameter directions differ.

Use `side` to select a knot side, or choose an incident chart on a seam. Both curvature queries raise `ValueError` for a rank-deficient tangent frame. Extreme weights or edits can introduce folds or singularities.

[See the G² edge comparison, construction and tests](research/connected-cages/g2.md) · [Compare cubic and quintic corners](research/connected-cages/regular.md)

### Check an edit for folds and offset limits

Use `diagnostics` for a point or a broadcast array. Use `check_region` to examine a whole connected chart or a whole spline panel. Both accept a signed offset in model units. Positive follows the oriented normal. The example continues with `rounded` above.

```python
u = np.linspace(0, 1, 51)
sites = rounded.diagnostics(chart, u, 0, offset=-0.02)
print(sites.focal_interval[0])  # open interval around zero at the first point
print(u[sites.offset_at_risk])

report = rounded.check_region(chart, offset=-0.02)
print(report.clear, report.boxes_checked)
for issue in report.issues:
    print(issue.reason, issue.bounds, issue.uv, issue.side)

# Recheck only charts influenced by a moved handle.
rounded.set_control_point(control, rounded.control_points[control] + [0, 0, 0.01])
reports = {f: rounded.check_region(f, offset=-0.02)
           for f in rounded.control_charts(control)}
```

For `SplinePanel` omit the chart argument. Both APIs use analytic derivatives. A singular sample leaves the other samples usable.

| Point result | Interpretation |
| --- | --- |
| `regular`, `normal`, `area` | Tangent rank test, oriented unit normal and area per unit parameter area. A singular chart can still have a limiting normal via `normal()`. |
| `condition_ratio` | Smaller divided by larger singular value of the tangent matrix. Near zero means poor conditioning in the current parameters. |
| `alignment` | Cosine with an optional `reference_normal`. Use a fixed direction to test a planar projection or pass a field of pre-edit normals at the sample sites. |
| `principal_curvatures`, `focal_interval` | Signed curvatures and the nearest focal distances on the negative and positive sides. An infinite endpoint means there is no local curvature limit in that direction. |
| `offset_factors`, `offset_singular`, `offset_at_risk` | The two factors are $1-d\kappa_i$. A zero factor signals collapse at the requested distance. Risk also includes crossing a limit on the way there or unavailable curvature. |

`check_region(..., reference_normal=(0, 0, 1), max_depth=6)` additionally tests for a positive projection onto the xy plane. A reversal can mean a fold in that projection. A curved sheet can also turn away while remaining regular. Omit the reference to allow that rotation.

Issues with reason `singular`, `orientation` or `offset` include a sample and the side to use when reproducing it. An `unresolved` box has no witness and needs closer inspection. Try increasing `max_depth`. A clear result requires every box to pass numerical bounds. Each side of a crease or knot is checked separately. Distant parts of a surface can still collide, and one-sided offsets can separate at a crease.

[See the fold and offset maps, derivation and numerical checks](research/connected-cages/diagnostics.md)

## Add detail to a spline panel

The whole panel has one parameter domain and one surface equation,
$S(u,v)=\sum_i R_i(u,v)P_i$. Each editable control $P_i$ has a compactly supported rational B-spline basis function $R_i$. Inserting a local knot segment introduces new controls and preserves the surface. The resulting knot lines can end inside the panel in T-junctions. The evaluator extracts Bézier cells from the same controls for fast queries.

```python
import numpy as np
from mesh_surf import SplinePanel

u, v = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11), indexing="ij")
cage = np.stack((u, v, 0.2*np.sin(3*u) + 0.1*u*v), axis=-1)
panel = SplinePanel(cage)
before = panel.point(0.56, 0.49)

# Find a short local knot line through the cursor. Inspect it before applying.
edit = panel.plan_insertion(0.5625, 0.49, axis="u")
print(edit.actual)  # constant u=0.5625, spanning v=0.25 to 0.75
print(len(edit.created) - len(edit.retired))  # one additional independent control
edit.apply()
np.testing.assert_allclose(panel.point(0.56, 0.49), before, atol=1e-14)

# Pick the new handle with most influence at the cursor, then lift it.
influence = panel.basis(0.56, 0.49)
handle = max(edit.created, key=lambda i: influence.get(i, 0.0))
panel.set_control_point(handle, panel.control_points[handle] + [0, 0, 0.025])
jet = panel.derivatives(0.56, 0.49)
print(jet.point, jet.du, jet.dv)
```

`cage[i,j]` is the control at u-index `i` and v-index `j`. The default degree is cubic in both directions with uniform, open-clamped knots. Supply `degree=(pu,pv)`, `knots=(ku,kv)` or a positive `weights` array for nonuniform or rational surfaces. Parameter coordinates follow the supplied knots. `SplinePanel.from_mesh(vertices, faces, corner=...)` also accepts unordered, consistently wound faces forming a rectangular quad grid. Original vertex IDs remain usable as control IDs. At the chosen corner the outgoing face edge points along increasing u. The default origin is the lowest-numbered corner.

The cursor selects the region of influence. The new position comes from knot insertion, so the initial shape is preserved. The number of new independent controls is the number created minus the number retired. A click on an existing knot in the selected direction calls for a continuity edit or a split along the other direction.

### Select continuity and inspect a proposed edit

On a regular bicubic panel, `continuity=2` selects a simple knot, `1` matches first derivatives and permits a curvature change, and `0` allows a crease. Lowering the continuity requirement preserves the current shape and grants additional control. For example:

```python
surface = SplinePanel(cage)
surface.edit_segment("u", 0.5, 0.25, 0.75, continuity=0)
left = surface.normal(0.5, 0.5, side="-+")
right = surface.normal(0.5, 0.5, side="++")
np.testing.assert_allclose(left, right, atol=1e-13)  # an edit can now separate them

smoother = surface.plan_segment("u", 0.5, 0.25, 0.75, continuity=1)
print(smoother.deviation_bound)  # conservative displacement in model units
smoother.apply()                 # exact restoration to floating-point precision
```

After a crease has been moved, call `plan_segment` for the stronger continuity and inspect the bound. `apply(tolerance=...)` accepts the proposed local fit within that tolerance plus floating-point roundoff. The fit keeps unaffected controls fixed. A failed fit or tolerance check leaves the surface intact. The bound also accounts for changes in the rational denominator. A stale plan must be recomputed after any control, weight or topology edit.

To undo a split after other edits, set `continuity` to the axis degree. This requests zero multiplicity and merges the cells. The example uses an untouched insertion so the inverse fits within roundoff.

```python
sheet = SplinePanel(cage)
sheet.edit_segment("u", 0.5625, 0.25, 0.75)
removal = sheet.plan_segment("u", 0.5625, 0.25, 0.75, continuity=3)
print(removal.deviation_bound)
removal.apply()
assert len(sheet.control_points) == 121
```

The kernel accepts exactly `(pu+1)*(pv+1)` supported controls per open cell (16 for bicubics). Every declared crease needs a basis function carrying its knot multiplicity. The editor rejects changes that would leave an ineffective crease fragment, an unsupported T-junction, or too many controls over a cell. A segment must traverse a basis support and end on transverse mesh lines.

- Use `plan_insertion(u,v,axis="u")` to search for a short simple segment through the cursor. Equal lengths favor a centered span.
- Use `plan_segment("u",x,v0,v1)` to specify exact endpoints. With `extend=True` on a simple line the editor tries enclosing spans in order of increasing length. An extension can reach a boundary.
- Inspect `requested`, `actual`, `created`, `retired`, and `affected_cells` before applying. Repeating an existing multiplicity is a no-op. Removal requires an existing segment. Reinserted controls receive fresh IDs.

### Evaluate, select handles and bound intersections

| API | Result |
| --- | --- |
| `point(u,v)`, `normal(u,v)`, `derivatives(u,v)` | Accept scalars or broadcastable arrays. Derivatives carry `point, du, dv, duu, duv, dvv` in knot coordinates. A collapsed tangent plane raises on a normal query. |
| `principal_curvatures(u,v)` | Two signed curvatures per point in ascending order, using the same orientation and side convention as `normal`. |
| `shape_operator(u,v)` | Symmetric 3×3 matrix per sample. Its tangent eigenvalues are the signed principal curvatures and it maps the normal to zero. |
| `side="++"` | The two signs select the u and v sides of an interior knot. Domain boundaries use their interior side. This also selects one-sided second derivatives at C¹ joins. |
| `basis(u,v)` | Sparse rational influence by active control ID. For fixed weights, moving a control by a vector moves this point by its influence times that vector. |
| `control_points`, `control_parameters`, `weights` | Snapshots indexed by control ID. Greville parameter coordinates can be used to display handles. Unaffected IDs survive topology edits. |
| `control_support(id)`, `control_knots(id)` | Parameter support rectangle and local u/v knot vectors. `set_control_point` and `set_weight` invalidate geometry caches only on the support of that handle. |
| `cells`, `segments` | Current knot mesh. A cell is `(u0,u1,v0,v1)`. A segment records the constant axis (0 for u, 1 for v), value, transverse start/end and multiplicity. |
| `cell_hull(cell)`, `plane_candidates(normal, offset, tolerance=0)` | The Euclidean Bézier control net bounds the entire rational cell for positive weights. The plane query returns possible intersections with `normal · position + offset = 0`. It performs broad-phase rejection. |

Local knot insertion and homogeneous control transfer use NumPy. Evaluation uses cached Bézier coefficients and analytic derivatives. The supporting handle IDs remain flat regardless of how often a detail is refined. The parameter lookup uses a spatial index. A topology preview builds a candidate layout and can test several layouts when looking for a suitable extension.

[Kernel audit, theory and benchmarks](research/kernel-audit/README.md) · [Fan experiment](research/unstructured-fans/README.md) · [Initial design research](https://github.com/abhi-k9/mesh-surf/blob/aaa0fe837728b04afb15d237caf6f2272ba5ebe4/research/flat-cage-splines/README.md)

## Find contacts and self-intersections

`spatial_bounds` and `intersections` accept `SplinePanel` and `SplineMesh` in any combination. Use the current edited geometry directly. Returned boxes and contacts are snapshots. Recompute them after editing.

```python
from mesh_surf import SplinePanel, intersections, spatial_bounds

floor = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
wall = SplinePanel([[[0.3, v, z] for z in (-1, 1)] for v in (0, 1)], degree=1)
boxes = spatial_bounds(wall, depth=1)
print(boxes[0].bounds, boxes[0].lower, boxes[0].upper)

report = intersections(floor, wall, tolerance=1e-8)
for hit in report.contacts:
    print(hit.first.uv, hit.second.uv, hit.distance)
    print(floor.point(*hit.first.uv), wall.point(*hit.second.uv))
if report.truncated or report.unresolved:
    print("Some regions need more work")
```

Call `intersections(surface)` for a self-check, including crossings inside a single cell. On a connected mesh, `intersections(mesh, first_charts=mesh.control_charts(handle))` compares the affected charts with the entire mesh. Supply `second_charts` to restrict the other side too. `spatial_bounds(mesh, charts=...)` accepts the same chart IDs. Each mesh site has a `chart` for use with `mesh.point(site.chart, *site.uv)`. Panel sites have `chart=None`.

| Query result | Meaning |
| --- | --- |
| `clear` | All pairs were excluded by the numerical bounds or local injectivity tests. |
| `contacts` | Pairs of evaluated sites within `tolerance` model units. Several can represent one crossing. A small gap inside the tolerance counts as contact. |
| `unresolved` | Pairs of parameter rectangles and spatial boxes that could still meet. Try increasing `max_depth` from its default of 5 per initial piece. |
| `truncated`, `pairs_checked` | The search stopped early if `truncated` is true. `max_pairs` defaults to 20,000 overlapping pairs after spatial pruning. |

A self-check excludes ordinary shared parameter sites. It searches for repeated positions. Minimum sheet thickness requires a separate analysis. For clearance between separate surfaces, pass the distance of interest as `tolerance`. A search can return contacts and still have unresolved regions. Only `clear` indicates that the search excluded everything in scope. The algorithm uses floating-point bounds and returns representative sites. Use the tracer below to follow the crossings. Checks apply to the current surface geometry, excluding hypothetical offsets.

[See a locally regular sheet crossing itself, the algorithm and the audit](research/connected-cages/intersections.md)

### Check small clearances far from the origin

Contact search, tangency tests and intersection tracing use local coordinates. The `point` fields and any unresolved boxes are in world coordinates. **Use `hit.distance` for the separation at the returned pair of sites.** Two different sites can round to identical world XYZ.

```python
import numpy as np
from mesh_surf import SplinePanel, intersections

origin = np.full(3, 2.0**40)
h = np.spacing(origin[0])
net = np.array([[[16*i, 16*j, 7*i] for j in (0, 1)] for i in (0, 1)])
a = SplinePanel(origin + h * net, degree=1)
b = SplinePanel(origin + h * (net + [0, 0, 1]), degree=1)

# The normal gap is about 0.916 times the world coordinate spacing.
assert intersections(a, b, tolerance=0.90*h).clear
(hit,) = intersections(a, b, tolerance=0.95*h).contacts
np.testing.assert_allclose(hit.distance, 16*h / np.sqrt(305))
assert hit.first.point == hit.second.point
```

A contact is a witness within tolerance. For a curve, retain the paired UV addresses even when consecutive world points coincide. Features lost when the input floats were first rounded cannot be recovered.

[See the clearance tests, grazing contacts and translated curves](research/connected-cages/contact_precision.md)

## Trace intersection curves

`trace_intersections` follows a regular crossing in both directions. It works with two edited splines or with one spline for a self-intersection. Each curve has ordered `spans` of `Contact` samples. A change of chart on either surface starts a new span. The two samples at the join describe the same position using the UV coordinates on their respective sides.

```python
from mesh_surf import SplinePanel, trace_intersections

# A plane cuts this quadratic graph in a circle of radius 0.2.
def square(a):
    return a**2, a**2 - a, (1 - a)**2

bowl = SplinePanel([
    [[i/2, j/2, x + y - 0.04] for j, y in enumerate(square(0.67))]
    for i, x in enumerate(square(0.33))
], degree=2)
plane = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
trace = trace_intersections(bowl, plane, chord_tolerance=1e-4)

for curve in trace.curves:
    print(curve.closed, curve.start_reason, curve.end_reason)
    for span in curve.spans:
        points = [pair.first.point for pair in span]
        uv_on_bowl = [pair.first.uv for pair in span]
        uv_on_plane = [pair.second.uv for pair in span]
        print(len(points) - 1, "chords")
for issue in trace.issues:
    print(issue.reason, issue.contact)
if trace.search.truncated or trace.search.unresolved:
    print("Some regions still need investigation")
```

| Option | Control |
| --- | --- |
| `tolerance=1e-8` | Maximum separation of the two evaluated positions at each sample, in model units. |
| `chord_tolerance=1e-4` | Target distance from a chord midpoint to a corrected point on the intersection. This is a sampled error estimate. |
| `max_step=None` | Optional upper limit on chord length in model units. Use a small value near very fine features. |
| `max_steps=2048` | Maximum accepted chords per direction per seed. A stop can leave a partial curve. |
| `isolate=False` | Enable [component isolation](#find-disconnected-intersections-and-hidden-loops) during automatic discovery for a more thorough search. |
| `seeds=None` | Run `intersections` with `max_depth` and `max_pairs` and retain its report as `trace.search`. Supply an iterable of `Contact` objects to start from known sites instead. Then `trace.search` is `None`. |

For a local search, pass `seeds=report.contacts` from a chart-restricted `intersections` call. Tracing can continue beyond that selection across smooth seams. Seed parameters are reevaluated on the current geometry. Repeat the search after edits.

Check both ends of each curve and any untraced seed in `issues`. A trace can close (`closed`), reach an open edge (`boundary`), or stop at a `crease`, ambiguous `vertex`, `singular` parameter, `step_limit` or `unresolved` correction. Near parallel normals, the second derivatives can suggest an `isolated` touch or a `branch` point. `tangent` covers remaining cases including coincident sheets. The tracer leaves branch choices to the caller.

The default search may find only one of several components in the same region. Neither an empty list of curves nor a successful trace proves complete coverage. The output is a numerical polyline for inspection and further processing. Boolean trimming and a certified error bound remain open.

[See the four-chart section, numerical method and accuracy study](research/connected-cages/tracing.md)

## Find disconnected intersections and hidden loops

Use `isolate=True` on `intersections` or `trace_intersections` when several curves could share a cell. The default search stops after one contact in each candidate pair. Isolation keeps subdividing when the derivatives and boundary checks leave room for another component. It costs more and leaves the editable surface unchanged.

```python
from mesh_surf import SplinePanel, trace_intersections

# The height (u-1/4)(u-1/2)(u-3/4) vanishes along three lines.
heights = [-3/32, 13/96, -13/96, 3/32]
sheet = SplinePanel(
    [[[i/3, v, z] for v in (0, 1)] for i, z in enumerate(heights)],
    degree=(3, 1),
)
floor = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
result = trace_intersections(sheet, floor, isolate=True, max_depth=8)
print(sorted(round(c.spans[0][0].first.uv[0], 3) for c in result.curves))
# [0.25, 0.5, 0.75]
if result.search.truncated or result.search.unresolved or result.issues:
    print("Some intersections may still be missing")
```

A box can contain a known contact and still appear in `unresolved`. Increase `max_depth` to resolve finer features and `max_pairs` if `truncated` is true. Inspect the endpoint reasons too. Near tangencies or coincidence, subdivision alone may never decide the topology. For closely spaced crossings, set `tolerance` below the separation of the sheets between the crossings. Reducing `chord_tolerance` only changes how a discovered curve is sampled.

When passing explicit `seeds`, request isolation on the earlier `intersections` call and keep its search report. The tracer skips discovery with supplied seeds.

[Compare nested loops, a hidden loop and two open arcs](research/connected-cages/isolation.md)

## Locate singular intersections

Call `singular_intersections` when the two surfaces may touch with a common tangent plane. It searches independently of the curve tracer. Ordinary transverse intersections are omitted, so an empty point list alone tells you little about whether the surfaces intersect.

```python
from mesh_surf import SplinePanel, singular_intersections

# The saddle meets z = 0 along two lines. Their crossing is the singular point.
saddle = SplinePanel(
    [[[u, v, (u - 0.3) * (v - 0.6)] for v in (0, 1)] for u in (0, 1)],
    degree=1,
)
floor = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
report = singular_intersections(saddle, floor)
for p in report.points:
    print(p.kind, tuple(round(t, 3) for t in p.contact.first.uv), len(p.directions))
    # branch (0.3, 0.6) 2
if report.unresolved or report.truncated:
    print("Some contacts still need inspection")
```

| Result | Interpretation |
| --- | --- |
| `isolated` | The sheets separate in every direction to second order. |
| `branch` | Two candidate tangent lines cross. Each unit vector in `directions` represents both signs in model coordinates. |
| `tangent` | Second derivatives leave the local geometry undecided. There may be one candidate line or none. |
| `report.regions` | Recognized shared areas. Each `boundary` lists paired polygon vertices in UV. `deviation_bound` estimates the maximum separation under this correspondence in model units. |

Each point gives both evaluated sites in `contact`, the sine of the angle between the normals in `normal_sine` and the two one-sided derivative choices in `sides`. A mesh vertex can have several chart addresses. To search one surface against itself, omit the second argument. To compare two copies including their common area, pass separate objects. Use `first_charts` and `second_charts` to limit mesh queries.

The defaults are `tolerance=1e-8`, `max_depth=4` per side and `max_pairs=20000`. The tolerance limits position error. Near misses must also pass a much tighter numerical residual test. Check `unresolved` and `truncated` even after finding a contact. The search handles selected overlap maps and leaves higher-order tangencies open. Use the [intersection graph](#follow-paths-through-intersection-junctions) to connect the regular branches.

[See the geometry, numerical checks and limitations](research/connected-cages/singular.md)

## Follow paths through intersection junctions

Use `intersection_graph` to split the intersection at crossings and follow each curve through them. The two panels below meet along a vertical line and a horizontal line. Each line has two edges because it passes through a junction.

```python
from mesh_surf import SplinePanel, intersection_graph

saddle = SplinePanel(
    [[[u, v, (u - 0.3) * (v - 0.6)] for v in (0, 1)] for u in (0, 1)],
    degree=1,
)
floor = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
g = intersection_graph(saddle, floor)
print(len(g.nodes), len(g.edges), len(g.paths()))  # 5 4 2

for path in g.paths():
    for span in g.path_spans(path):
        uv_on_saddle = [q.first.uv for q in span]
        uv_on_floor = [q.second.uv for q in span]
        points = [q.first.point for q in span]

if g.issues or any(r.unresolved or r.truncated for r in (g.search, g.singular)):
    print("The graph may be incomplete")
```

- `g.nodes` records each node's `kind`, representative `contact`, incident `ends`, `degree` and paired `continuations`. A closed curve without junctions gets one `closed` node. A loop uses two ends at the same node. Isolated touches have degree zero.
- Each edge has `start` and `end` indices into `g.nodes`. Its `spans` retain both chart addresses at smooth seams. A crease stops continuation even when two edges meet there.
- `g.paths()` groups the edges into ordered traversals. An `EdgeEnd` identifies an edge by index and specifies which end to enter. `g.path_spans(path)` handles reversal and preserves the repeated samples at joins. Interpolate UV only within one span.
- Omit the second surface for a self query. Use `isolate=True` to look for additional disconnected curves. The [tracing options](#trace-intersection-curves) for distance, step and search limits apply. Each search gets its own `max_pairs` budget. `g.singular.regions` holds supported area overlaps separately.

This numerical graph can miss components. Higher-order contacts and nearly parallel crossings can leave paths incomplete. Check both search reports even when every attempted trace succeeded. A closed path can cross itself, so it may need splitting before use as a trim boundary.

[Compare two junctions, a line crossing a circle and a figure eight](research/connected-cages/graph.md)

## Extract surface regions

`surface_regions(surface, graph)` partitions a spline panel or mesh along the sampled intersection curves. It follows the boundary of each region at a junction. For example, the two paths of a saddle section divide the panel into four regions.

```python
from mesh_surf import SplinePanel, intersection_graph, surface_regions

saddle = SplinePanel(
    [[[u, v, (u - 0.3) * (v - 0.6)] for v in (0, 1)] for u in (0, 1)],
    degree=1,
)
floor = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
g = intersection_graph(saddle, floor)
result = surface_regions(saddle, g)
if result.issues:
    print("Inspect the partition", result.issues)
else:
    (index,) = result.locate(0.1, 0.2)
    region = result.regions[index]
    print(len(result.regions), round(region.uv_area, 3))  # 4 0.18
    for loop in region.loops:
        for span in loop.spans:
            print(loop.kind, span.chart, span.edge, span.uv[0], span.uv[-1])

on_floor = surface_regions(floor, g, side="second")
```

- Use `side="first"` (default) or `"second"` in the order passed to `intersection_graph`. Use `side="both"` to cut along both parameter traces of a self-intersection. Pass the original surface object for that side. Editing either input invalidates the graph for partitioning. The default `tolerance=1e-8` checks stored sites against the current surface in model units.
- `result.locate(u, v, chart=chart_id)` returns the indices of all regions containing a mesh site. Omit `chart` on panels. A site on a cut can belong to several regions.
- Each region has `pieces` with a counterclockwise `outer` ring and clockwise `holes` in each chart. `uv_area` sums polygon areas in native UV units. Surface stretching changes the corresponding 3D area.
- `region.loops` follows the actual boundaries across charts, keeping the region to the left. On a disk, `region.outer` and `region.holes` distinguish the outer loop and holes. On closed cages and other topologies, loops have kind `"boundary"` and the API leaves the choice of outside open. `loop.simple` is false when both sides of a cut occur on one walk.
- Each `span` gives native `uv` samples on one `chart`. Its `edge`, `side` and `forward` identify the source graph edge and direction. These fields are `None` for an uncut portion of the original surface boundary.

**Check `result.issues` before using the partition.** Unresolved searches can leave tentative regions. Truncation, trace failures, shared areas and invalid cut layouts can prevent extraction. The polygons approximate the traced geometry and leave the spline unchanged.

[See nested holes, a figure eight and a four-chart cut](research/connected-cages/regions.md)

## Measure surface area

`surface_area(surface, bounds)` returns numerical `lower` and `upper` area bounds in squared model units. Supply a native rectangle `(u0, u1, v0, v1)` or omit it for the full panel. For a connected cage, `surface_area(mesh)` includes every chart once under a shared work budget. Use `chart=0` for one mesh chart. A rectangular mesh window requires an explicit chart. The method integrates the length of the tangent cross product, splitting at cell boundaries. Overlapping parameter regions count with multiplicity. These floating-point enclosures use a numerical margin.

Use `method="centered"` on regular rectangles to tighten the default `"range"` enclosure. On trimmed surfaces each triangle uses its own UV centroid and carries uncertainty from midpoint cuts. A midpoint or centroid sample and bounds on the Jacobian gradient cancel first-order variation in the mean. Singular or unresolved cells retain the range bound. This trades extra work per cell for faster convergence on smooth geometry.

Set `area_tolerance` to request an absolute interval width. Without it the initial cell enclosures are returned. `max_depth` (8) and `max_elements` (100000) limit refinement. The latter counts initial elements and every evaluated child. A budget too small to cover the initial domain raises `ValueError`. Otherwise inspect `converged`, `reason` and `width`. Even an unfinished check covers the whole requested domain.

For rectangular cells with most variation in one direction, try `subdivision="directional"`. Each pass evaluates both ways of bisecting a cell and keeps the pair with the narrower total interval. All four evaluations count when both midpoints are representable. If one axis runs out of floating-point resolution, the other can still be bisected for two evaluations. The default `"quarters"` splits both axes together. [Area experiments](research/connected-cages/area.md) · [Centered rule and convergence study](research/connected-cages/integration.md)

On a trim, `subdivision="directional"` tries the three edge bisections of each selected triangle and keeps the tightest pair. The six trial children count toward the budget. This can save work on extrusions with a dominant direction. Use a higher depth limit since each retained split has only two children.

`surface_area(trim)` integrates over all selected UV polygons, including holes. It uses the current spline derivatives over parameter triangles. The interval applies to the existing polygonal cut. It excludes uncertainty in tracing the original intersection. Rebuild a stale trim before measuring it. Centered integration fits initial triangles to C0 lines when the work budget allows it. With a smaller budget it keeps the full range across unresolved creases.

## Locate the surface centroid

`surface_centroid(surface, bounds, tolerance=0.01)` encloses the area-weighted center of the spline image. Pass the same panel window, mesh chart or trim as for area. `CentroidBounds.lower` and `upper` give read-only XYZ vectors. `width` is the widest coordinate interval in model units. Omit `tolerance` for an initial estimate. Check `converged`, `reason` and `elements_checked` before using a result. If positive area cannot be established the centroid can be unbounded. Use `result.error_interval(point)` for lower and upper Euclidean distances from a candidate XYZ center. A positive lower bound rules out the candidate within numerical precision.

`surface_inertia(surface, density=1.0, tolerance=0.01)` integrates the thin-sheet inertia tensor on the spline image. Supply a positive mass per unit area. The default reference is the area centroid. Set `about=[x,y,z]` for another point. The same window, trim, subdivision and work controls apply. `InertiaBounds.lower` and `upper` are symmetric arrays of entrywise bounds, with `width` the largest entry width in mass times squared model length. They do not order tensors by positive definiteness. Unresolved moments can give infinite intervals. `result.error_interval(tensor)` bounds the Frobenius norm of the difference from a candidate tensor. Use matching axes, reference point and density.

For example, measure a weighted cage after editing a shared crease. Each tolerance is an absolute width in the units of that quantity.

```python
from mesh_surf import SplineMesh, surface_area, surface_centroid, surface_inertia

cage = SplineMesh(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
    [(0, 1, 2, 3), (1, 4, 2)],
    weights=[1, 0.8, 1.3, 0.75, 1],
    corner_rule="g2",
)
handle = cage.set_crease(1, 2)
cage.set_control_point(handle, cage.control_points[handle] + [0, 0, 0.05])
cage.set_weight(handle, 1.2)
for result in (
    surface_area(cage, method="centered", area_tolerance=0.05),
    surface_centroid(cage, tolerance=0.05),
    surface_inertia(cage, tolerance=0.05),
):
    if not result.converged:
        raise RuntimeError(result.reason)
    print(result.lower, result.upper)
```

These numerical bounds require representable local derivatives, element areas and covariances. The [mixed-cage study](research/connected-cages/integration.md) checks all three quantities against independent quadrature.

## Compute surface properties together

`surface_properties(surface, area_tolerance=0.05, centroid_tolerance=0.01, inertia_tolerance=0.02)` returns `area`, `mass`, `centroid` and `inertia` enclosures from one centered integration. It accepts the same domain, density, reference point, subdivision and work limits as `surface_inertia`. Each element counts once toward `elements_checked`. Only supplied width targets drive refinement. The search gives greater weight to whichever interval exceeds its own target by the largest factor. Omit all targets for the initial partition. Inspect `converged`, `unmet` and `reason` when a budget runs out.

The `mass` interval multiplies area by uniform areal `density`. Set `mass_tolerance` to control its width in mass units. Supplying both mass and area targets honors the tighter requirement, including the rounding allowance on mass.

See the [joint integration audit](research/connected-cages/properties.md) for work counts on a trimmed and an untrimmed rational cylinder.

### Resume a measurement during editing

`SurfaceIntegration(surface, bounds, chart=chart, subdivision="quarters")` retains the active partition. Call `plan.measure(area_tolerance=0.01, max_elements=500)` again with a tighter target or larger cumulative work cap. Reused cells consume no new evaluations. Changing `density` or `about` reuses the geometric data. Depth limits constrain new cuts. After moving or reweighting panel controls, `plan.refresh()` updates leaves inside their basis supports and returns the new evaluation count. For a mixed cage the refresh uses all incident chart quadrants, including both sides of a shared seam. The cap remains cumulative. Rebuild a stale trim after editing either input.

Inspect `plan.work` after a measurement. `new_evaluations` counts work on that call, `elements_checked` is cumulative, and `active_elements` and `deepest_level` describe the retained partition. Discarded directional trial children count toward work only.

After panel knot insertion or continuity edits, `refresh` compares both old and new basis supports and splits affected rectangles at new knots. Existing refinements elsewhere remain active.

On connected cages `refresh` also tracks inserted and retired detail handles, crease changes and local chart segments. A previously dormant profile can introduce new cell boundaries when its handle moves.

`plan.cells()` returns a detached, read-only partition snapshot with `charts`, `levels`, `area_bounds` and interval-valued corners `uv_lower`, `uv_upper`. A panel uses chart −1. Each rectangle has two opposite corners, each trim triangle three vertices. Sorting by the difference of the area endpoints locates regions with high area uncertainty. The aggregate may be tighter because it retains information from earlier partitions.

```python
from mesh_surf import SurfaceIntegration

plan = SurfaceIntegration(cage)
first = plan.measure(area_tolerance=0.02, max_elements=500)
refined = plan.measure(area_tolerance=0.02, max_elements=10000)
print(first.reason, refined.area.width, plan.work.new_evaluations)
cage.set_weight(handle, 1.1)
updated = plan.refresh()
after = plan.measure(area_tolerance=0.02)
print(updated, after.area.width, after.reason)
```

### Moments about specific axes

`result.inertia.axis_moment(direction)` bounds the scalar moment about a line through the integration reference. Supply a finite nonzero XYZ direction of any length. Use `about` when measuring to choose a point on that line. By default the line passes through the sheet centroid.

`result.inertia.principal()` gives ascending moment intervals. An `isolated` flag means that interval is separated from both adjacent intervals where present. Overlap leaves separation unresolved. These are moments about the chosen reference point. Omit `about` for centroidal principal moments.

Use `principal_tolerance` in `surface_properties` or `plan.measure` to refine until the widest interval in `result.principal` meets that width. Repeated eigenvalues can meet a width target without resolving a unique axis.

### Compare with a triangular mesh

`result.compare_facets(mesh)` measures a completed triangular sheet using the saved density and inertia reference. It returns absolute mass, Euclidean centroid and Frobenius inertia error intervals. The default compares each tensor about its own centroid. With `about` both use the same fixed point. Supply a mesh of the same retained region in the same model coordinates.

Use `errors.check(mass_tolerance=0.01, centroid_tolerance=0.001)` to check one or more physical discrepancies. A pass requires all selected upper bounds to meet their limits. A lower bound strictly above its limit proves an exceedance within the numerical model. Check `decided`, `passed`, `exceeded` and `unresolved` to distinguish a failure from an inconclusive interval.

`plan.check_facets(mesh, mass_tolerance=0.01)` refines the spline integration until the triangular sheet passes all selected physical error limits or exceeds one. It holds the mesh fixed. If the budget expires before a decision, inspect `reason` and resume with a larger cap. In `measure` the tolerances control interval widths, while in `check_facets` they limit discrepancies.

### Choose a mesh by physical error

`tessellate_to_properties(trim, chord_tolerance=0.1, mass_tolerance=0.01)` starts with a crease-conforming tessellation of the retained UV region. Select mass, centroid or inertia limits and supply matching `density` and `about` if needed. When the comparison proves a limit is exceeded, it quarters the chord target and tries again, for at most `max_passes` (default 6). `max_elements` and `integration_depth` limit the shared integration. Each new pass starts with the last indexed UV triangulation and keeps the existing crease cuts. `mesh_depth` limits new refinement levels per pass. `max_triangles` caps the whole mesh. Check `converged`, `reason` and `check` before using `mesh`. An incomplete mesh has no comparison. Use `bounded=True` for numerical full-triangle chord bounds. As in `trim.tessellate`, `normals=True` returns one-sided corner normals. Pass `normal_tolerance` in radians to constrain angles and `bound_normals=True` to request full-triangle angular bounds throughout the search.

Inspect `history` to see each candidate's chord target, triangle count, additional integration work and decision. Earlier meshes are released. A close call can take more integration work than a clear rejection. Mesh refinement can stop on an inconclusive comparison, so inspect `reason` even if the geometric tolerances were met.

```python
from mesh_surf import TrimmedSurface, tessellate_to_properties
from mesh_surf import SplinePanel, intersection_graph, surface_regions

def plate(z):
    return SplinePanel([[[i, j, z] for j in (0, 1)] for i in (0, 1)], degree=1)

sheet = plate(0)
partition = surface_regions(sheet, intersection_graph(sheet, plate(-1)))
view = TrimmedSurface(sheet, partition, keep=0)
fit = tessellate_to_properties(
    view, bounded=True, density=12,
    mass_tolerance=1e-7, centroid_tolerance=1e-7, inertia_tolerance=1e-7,
)
assert fit.converged and fit.check.passed
assert sum(p.new_evaluations for p in fit.history) == fit.elements_checked
```

For a comparison close to its threshold try `strategy="adaptive"`. When all unresolved error intervals are at most one tolerance wide, the search may defer the decision and try a finer candidate. Adaptive chord targets step below the current measured or bounded residual to avoid repeating the same mesh after angular refinement. A `deferred` comparison in `history` remains undecided. The last pass uses the remaining integration budget. The default `"decisive"` strategy resolves each comparison before tightening the chord target.

If a speculative mesh hits a limit, the adaptive strategy spends the remaining integration budget checking the previous complete candidate. The history entry records `fallback_reason` and the chord target actually checked. Success still requires every requested error bound to pass.

When the integration cap is reached, adaptive fitting checks whether the reference intervals could still admit a passing mesh. The smallest attainable worst-case error for a box is half its diagonal in the comparison norm. If this exceeds a requested limit, the search stops. Otherwise a finer sheet may pass without any new integration samples.

See the [adaptive budgeting study](research/connected-cages/budget.md) for bounds, work counts and the trade between triangle count and integration effort.

## Check normal variation before meshing

`normal_cone(surface, bounds, chart=0)` returns a `NormalCone` over `(u0, u1, v0, v1)`. Omit `chart` for a panel and omit `bounds` for the whole native domain. By default the axis follows the center normal. Pass `direction=(0, 0, 1)` for a fixed orientation or if the center normal is undefined. `half_angle` is a numerical upper angle in radians. Infinity means regularity is unresolved. A crease on the perimeter contributes only the inward limit. The query covers the full rectangle, including both sides of any crease strictly inside.

Increase `max_depth` from zero to tighten the cone by subdivision. `target_angle` in radians stops work on rectangles already within the target. Compare `half_angle` with the target to decide whether it passed. `boxes_checked` counts the root and children. If a complete step would exceed `max_boxes` (default 4096), `budget_exhausted` is true and the last complete bound remains available.

For many windows on the same chart use `normal_cones(surface, windows, chart=0)`. The `(N, 4)` array is processed in order using one derivative snapshot. Omit `chart` for a panel. Each result uses one pass and either its center normal or a shared `direction`. Follow up on uncertain rows with `normal_cone` and a subdivision budget.

Use `allow_poles=True` with either cone query to include limiting normals at singular cubic corners. Check `bounded` for a finite angle and `regular` when every native tangent frame must have full rank. `contains_pole` identifies a built-in singular corner even if the bound is inconclusive.

## Evaluate and tessellate a trim

`TrimmedSurface` restricts evaluation to selected regions of the original spline. The control IDs, rational weights, UV coordinates and derivatives stay the same. This example cuts a circular hole in a quadratic bowl and keeps the part containing the lower left corner.

```python
from mesh_surf import SplinePanel, TrimmedSurface, intersection_graph, surface_regions

# Quadratic Bernstein coefficients of (t - 0.5)**2
q = [0.25, -0.25, 0.25]
bowl = SplinePanel(
    [[[i / 2, j / 2, x + y - 0.25**2] for j, y in enumerate(q)]
     for i, x in enumerate(q)], degree=2,
)
plane = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in (0, 1)], degree=1)
graph = intersection_graph(bowl, plane, chord_tolerance=0.0005)
regions = surface_regions(bowl, graph)
if regions.issues:
    raise RuntimeError(regions.issues)
(outside,) = regions.locate(0, 0)
trim = TrimmedSurface(bowl, regions, keep=outside)
print(trim.contains([0.1, 0.5], 0.5))  # [ True False]
print(trim.normal(0.1, 0.5))
assert trim.basis(0.1, 0.5) == bowl.basis(0.1, 0.5)

mesh = trim.tessellate(chord_tolerance=0.002, normals=True)
if mesh.truncated:
    raise RuntimeError(f"{mesh.reason} with sampled error {mesh.max_error:g}")
triangles_xyz = mesh.vertices[mesh.triangles]
assert mesh.corner_normals.shape == triangles_xyz.shape
```

- Use `(u, v)` on panels or `(chart, u, v)` on meshes. `contains` includes the boundary. `on_boundary` detects cuts and natural boundaries, including a slit with the same region on both sides. Uncut chart seams are interior. `regions.locate` gives all possible region IDs on a cut.
- Pass one index or an iterable to `keep`. Each region remains a separate face, even if both sides of a cut are selected. The constructor rejects empty, tentative, stale and mismatched partitions. After editing either input, `trim.stale` becomes true. Rebuild the graph, partition and view.
- `point`, `normal`, `frame`, `derivatives`, `basis`, `diagnostics`, `shape_operator` and `principal_curvatures` accept the original `side=` option. Choose the chart and knot side for one-sided values. A batch containing an excluded point raises `ValueError`. Filter it with `contains` first.
- `TrimMesh` stores read-only `vertices`, indexed `triangles` and oriented `boundary_edges`. Per-triangle `charts` (−1 on panels), `regions` and `uv` of shape `(triangle_count, 3, 2)` preserve the source addresses. Shared seam positions have one vertex index. Each incident chart retains its own UVs for evaluating normals.

### Compare the stored mesh area with the spline

`facet_areas` gives a read-only area per triangle on a trim mesh, shell or solid. `facet_area` sums these values, including the walls of cavities. Compare a complete mesh with the same retained UV region. The interval below describes the absolute difference from the supplied numerical mesh area. A zero lower endpoint means the check cannot resolve a difference.

```python
from mesh_surf import surface_area, normal_cone

integral = surface_area(trim, area_tolerance=0.1)
print(integral.lower, integral.upper, integral.reason)
print(mesh.facet_area, integral.error_interval(mesh.facet_area))

# Test the normal direction over a retained corner of the original bowl.
cap = normal_cone(bowl, (0, 0.1, 0, 0.1), direction=(0, 0, 1), max_depth=2)
assert cap.regular and cap.half_angle < 1.0
```

### Keep one-sided normals at creases

Pass `normals=True` to `tessellate` or `synchronize_trims`. On a complete mesh, `corner_normals[i, j]` is the oriented unit normal of the source spline at `uv[i, j]` in `charts[i]`. The read-only XYZ vectors follow **triangle corners**. Shared vertex IDs can have distinct normals on each face. At a knot the evaluation takes the side toward the UV triangle centroid, using the plus side on a tie.

The option samples the source surface after meshing. It does not insert edges along knots or bound angular variation within a triangle. A triangle spanning a crease may still shade across it. The field is `None` by default and on truncated meshes. Undefined normals raise `ValueError` for a single trim. Synchronization reports `undefined_normal` and withholds both meshes. [Examples and checks](research/connected-cages/frames.md#triangle-corners)

Use `conform_creases=True` on `trim.tessellate` or `synchronize_trims` to put edges along interior C⁰ knot segments before adaptive refinement. This follows the selected multiplicity even when the current control points happen to give a smooth shape. Finite segments stop at their endpoints and clip to the kept regions. Chart boundaries already follow mesh edges. The required edges count toward `max_triangles`. An insufficient initial budget raises `ValueError` for a single trim and returns a `mesh_limit` issue for synchronized trims. Combine with `normals=True` for [separate directions on each side of a ridge](research/connected-cages/creases.md).

With this option, `mesh.crease_edges` is a read-only `(E, 2)` integer array indexing `mesh.vertices`. Each pair is sorted and appears once. It includes explicit cage creases and the retained parts of C⁰ knot intervals, even after adaptive subdivision. Open boundaries alone do not count. An empty table means no selected crease survived. The default is `None` when the option is off. Use `mesh.vertices[mesh.crease_edges]` for XYZ line segments.

Use `mesh.corner_angles` for the read-only `(T, 3)` angular differences between the oriented triangle normal and each analytic corner normal. `mesh.max_corner_angle` gives the largest in **radians**. Both are computed on demand on trim meshes, shells and solids. They are `None` without corner normals. A collapsed or numerically singular facet reports infinity. [Quadratic bowl comparison](research/connected-cages/angles.md)

To refine against an angular target, use `trim.tessellate(chord_tolerance=0.01, normal_tolerance=0.1)`. The optional limit in radians must be positive and at most π. It enables crease conformity and corner normals. The tessellator checks both tolerances and records the largest angular discrepancy at three corners, three edge midpoints and the centroid of every triangle in `normal_errors`. `max_normal_error` gives the overall maximum, including on the last pass of a truncated result. Both are `None` without an angular target. This is a sampled angular check even when `bounded=True` is used for position.

With `normal_tolerance` set, pass `bound_normals=True` to `trim.tessellate` for a [numerical angular bound](research/connected-cages/normal_bounds.md) over every UV triangle. `normal_bounds` is read-only and `normal_bound` is its maximum in radians. Inconclusive regularity or a collapsed facet gives infinity. Check `truncated` and `reason` before using the result. This option is independent of `bounded`, which controls positional error. The enclosures include a numerical margin and use ordinary floating-point arithmetic.

By default a retained singular cubic corner stops angular bounding with `reason="singular_parameter"`. To include its limiting normal, combine `allow_poles=True` with `bound_normals=True` and a `normal_tolerance` on `tessellate`, `synchronize_trims` or `tessellate_to_properties`. The check uses the weighted Jacobian over each incident polynomial span. A collapsed facet or an unresolved direction can still prevent convergence.

Use `mesh.normal_angle_bounds([0, 0, 1])` to check surface orientation against a fixed direction. The last axis contains the smallest and largest possible angles in radians, including the full facet error. An interval entirely below π/2 means the facet's source normals face that direction. A straddling interval is inconclusive. The method also works on shell, solid and point query results and returns `None` without angular bounds.

### Check tessellation accuracy and limits

Set `chord_tolerance` on `intersection_graph` to control how finely the cut is traced. Tessellation refines the **existing UV polygons** using a separate model-space `chord_tolerance` (default `0.001`). The tessellator measures `max_error` at triangle corners, edge midpoints, centroids and spline cell probes. It compares the spline in local coordinates with the **actual stored triangles**. The default can miss peaks between probes. Neither mode can recover missing cut detail.

When a shorter edge fails in an obtuse UV triangle, the tessellator also marks the side opposite the obtuse angle. This prevents repeated short-edge splits from leaving a [long diagonal untouched](research/connected-cages/seam_bounds.md#an-interior-diagonal-that-survives-every-pass). The split is shared by both incident triangles. Synchronized trim edges remain fixed during face refinement.

Check `truncated` before using a mesh. The last complete pass is available for inspection. A budget too small for the initial triangulation raises `ValueError`.

| `reason` | What to do |
| --- | --- |
| `None` | The requested checks passed. In bounded mode this includes every triangle’s error bound. |
| `depth_limit` or `triangle_limit` | Inspect `max_error` and, if requested, `error_bound`. Consider increasing `max_depth` (default 10) or `max_triangles` (default 200000). |
| `position_precision` | The largest corner residual, `max_vertex_error`, exceeds the tolerance. Further splits retain that vertex. Work closer to the origin or review the requested accuracy. |
| `bound_precision` | The numerical allowance alone or together with a retained corner residual exceeds the target. Inspect `max_vertex_error` and the local model scale. More splits cannot resolve this bound. |

For example, a quadratic arch rises half a coordinate spacing above its endpoints. Its controls can be stored exactly at this offset, but the mesh midpoint rounds down.

```python
import numpy as np
from mesh_surf import SplinePanel, TrimmedSurface, intersection_graph, surface_regions

offset = 2.0**40
h = np.spacing(offset)
net = [[[12 * i, y, z] for y in (0, 24)] for i, z in enumerate((0, 1, 0))]
arch = SplinePanel(offset + h * np.array(net), degree=(2, 1))
cutter = SplinePanel([[[u, v, -2] for v in (0, 1)] for u in (0, 1)], degree=1)
uncut = surface_regions(arch, intersection_graph(arch, cutter))
far_mesh = TrimmedSurface(arch, uncut, keep=0).tessellate(chord_tolerance=h / 8)
assert far_mesh.truncated and far_mesh.reason == "position_precision"
assert far_mesh.max_vertex_error == h / 2
```

[Topology checks and exact error comparison](research/connected-cages/trim.md) · [Translated arches and missed peaks](research/connected-cages/tessellation_precision.md)

### Bound the error between probes

Pass `bounded=True` for a conservative numerical check over **every retained UV triangle**. The default sampled mode costs less and works well for previews. For a final mesh, compare the requested tolerance with `error_bound` and check `truncated`. A bound above tolerance can also mean the check was inconclusive.

This example uses the trimmed bowl above.

```python
checked = trim.tessellate(chord_tolerance=0.002, bounded=True)
if checked.truncated:
    raise RuntimeError(f"{checked.reason} with upper bound {checked.error_bound:g}")
assert checked.max_error <= checked.error_bound <= 0.002
worst_triangle = checked.error_bounds.argmax()
```

- `error_bounds` is a read-only array in triangle order. `error_bound` is its maximum. Both are `None` in sampled mode. `max_error` always reports the sampled residual.
- The bound compares the spline with the stored triangle at matching UVs. It includes rounded vertices, local edits and internal knot crossings. It uses floating-point derivative intervals with a roundoff allowance. It gives no formal arithmetic guarantee.
- Bounds can require more triangles and time. The [study and counterexamples](research/connected-cages/tessellation_bounds.md) compare agreement with continuous maxima and show the cost on trimmed and locally edited surfaces.

## Synchronize two trim boundaries

`synchronize_trims` creates one sequence of vertex IDs for each intersection edge shared by two selected trim boundaries. The surfaces keep their own UV coordinates. This example uses the bowl, plane and intersection graph from the [trim example](#evaluate-and-tessellate-a-trim). Keep the **inside** on both surfaces to make a bowl with a flat lid.

```python
from mesh_surf import TrimmedSurface, surface_regions, synchronize_trims

lid_regions = surface_regions(plane, graph, side="second")
(inner,) = regions.locate(0.5, 0.5)
(disk,) = lid_regions.locate(0.5, 0.5)
basin = TrimmedSurface(bowl, regions, keep=inner)
lid = TrimmedSurface(plane, lid_regions, keep=disk)
pair = synchronize_trims(basin, lid, gap_tolerance=0.0002, chord_tolerance=0.002, normals=True)
if pair.issues:
    raise RuntimeError(pair.issues)

(rim,) = pair.seams
print(len(rim.vertices) - 1, "segments, sampled gap", pair.max_gap)
vertices = pair.first.vertices
assert vertices is pair.second.vertices
```

Use two distinct source surfaces with views built from the **same graph object**, in graph order. Keep one side of each common cut on each surface. Natural boundaries and cuts present on only one selection remain free. `pair.views` contains the two corresponding views after any refinement of the UV polygons. The original views stay unchanged.

- Add `bound_normals=True` to require numerical angular bounds on both trimmed faces. `pair.normal_bound` is their maximum. On a face refinement failure, `issue.normal_bound` reports the largest attempted bound. Its triangle can differ from the worst sampled triangle. The bound compares each facet with its own surface and does not bound the angle between surfaces.
- `normal_tolerance` in radians applies to **each face independently**. It permits a sharp join between them. Before fixing the seam, the tessellator also splits segments where either surface's endpoint normals turn by more than this amount. Both meshes must pass the seven-sample check. Interior diagonals may change to improve triangle shape. Segment, depth and mesh limits still apply.
- Use `conform_creases=True` to retain C⁰ intervals inside both faces. The tracer splits the graph at sharp contacts. Synchronization rechecks the selected boundary edges after inserting constraints. An unmatched break returns a `boundary` issue and an insufficient initial triangle budget returns `mesh_limit`. Both withhold the pair.
- Each `TrimSeam` gives the graph `edge`, ordered `vertices`, paired contact `spans` and the traversal direction of both boundaries. A closed seam repeats its first vertex. Both meshes retain their original winding, per-corner UVs and region IDs. The tessellator samples each side of a diagonal between rim vertices unless the diagonal is itself a seam segment. The [shell assembler](#assemble-and-check-a-shell) can orient the triangles across all seams.
- `gap_tolerance` (default `0.0001`) checks the separation of the two UV traces in model units. `vertex_gap` measures separation at vertices. `max_gap` includes three interior probes per segment. A straight cut can still have a gap if the two parameterizations run at different speeds.
- Shared vertices are checked again after rounding to world coordinates. A `position_precision` issue means a rounded seam or a mesh vertex fails a sampled tolerance. If `edge` is `None`, `error` gives the largest corner residual in the affected mesh. Keep the model in a local frame when available world spacing is too coarse.
- `chord_tolerance` (default `0.001`) controls interpolation error. Pass `bounded=True` to require [full-triangle bounds](#bound-the-error-between-probes) on both meshes. This also checks the gap bound against `gap_tolerance` over every paired segment. `max_segments=20000` limits the common edges together. `max_triangles=200000` applies to each mesh. `max_depth=10` applies separately to paired sampling and interior refinement. If synchronization fails, `pair.issues` describes the problem and both meshes are `None`.

When a budget runs out, inspect `pair.issues[0]`. A failed seam rotation check includes `normal_turn` in radians and identifies `side` (`"first"` or `"second"`), `edge` and `chord`. For a `mesh_limit` issue, `mesh_reason` distinguishes `initial_limit`, `triangle_limit`, `depth_limit` and `protected_edge`. If angular samples were evaluated, `normal_error` gives the largest angle and `normal_triangle` gives the three UV corners of the affected triangle in `normal_chart` and `normal_region`. `error` stays in model units.

These checks are numerical. A successful pair can still have open boundaries, nonmanifold vertices or self-intersections. [See the exact gap calculation and shared rim checks](research/connected-cages/sync.md).

### Bound the gap along a seam

The default synchronization checks the endpoints and three interior sites on each segment. Even a straight cut can exceed the target between those sites. To check the full segment, use `bounded=True` with the same bowl and lid.

```python
checked_pair = synchronize_trims(
    basin, lid, gap_tolerance=0.0002, chord_tolerance=0.002, bounded=True
)
if checked_pair.issues:
    raise RuntimeError(checked_pair.issues)
assert checked_pair.max_gap <= checked_pair.gap_bound <= 0.0002
assert checked_pair.max_chord_error <= checked_pair.chord_bound <= 0.002
for seam in checked_pair.seams:
    i = seam.gap_bounds.index(seam.gap_bound)
    print(seam.edge, seam.vertices[i:i + 2], seam.gap_bound)
```

- `gap_bound` is the largest numerical upper bound across the pair or one seam. Each `seam.gap_bounds[i]` covers the segment from `vertices[i]` to `vertices[i+1]` in graph order. These bounds are `None` in sampled mode. `max_gap` always describes measured values.
- The check compares positions at matching fractions of the two UV traces, before welding. It can add shared vertices and repartition the selected faces. It uses floating-point derivative intervals with a roundoff allowance. It cannot establish the accuracy of the original intersection graph.
- When a budget prevents refinement, `issue.gap` may be below the target while `issue.gap_bound` is above it. Inspect `issue.edge` and `issue.chord` when available. A failed pair withholds both meshes.
- Two traces can agree everywhere while bending away from their shared straight edge. `chord_bound` limits the deviation of **either** trace from the stored edge, including rounding at its endpoints. `seam.chord_bounds` follows the same indexing as `seam.gap_bounds`. Bounded synchronization splits the shared edge if either test requires it, before meshing the faces. Compare `max_chord_error` with `chord_bound` on a successful pair or `issue.error` with `issue.chord_bound` on a failed segment.
- Beside a shared edge the tessellator can [tighten a triangle bound](research/connected-cages/seam_bounds.md#checking-the-face-beside-a-fixed-edge) using additional evaluations, without inserting vertices. This check stops at 64 intervals per side. If a bound remains inconclusive and the mesh budget runs out, synchronization still withholds both faces.

[Examples with analytic seam gaps, costs and limitations](research/connected-cages/seam_bounds.md)

## Assemble and check a shell

Use `assemble_shell` to combine tessellated trims or synchronized pairs. It checks how triangles meet along edges and around vertices, then orients each component. Continue with the [capped bowl](#synchronize-two-trim-boundaries) above.

```python
from mesh_surf import assemble_shell, check_shell

open_bowl = assemble_shell(pair.first)
assert not open_bowl.watertight and len(open_bowl.boundary_loops) == 1

shell = assemble_shell(pair)
assert shell.watertight, shell.issues
assert shell.corner_normals.shape == (len(shell.triangles), 3, 3)
(body,) = shell.components
assert body.genus == 0 and body.euler_characteristic == 2
print(body.volume, "mesh volume,", shell.flipped.sum(), "triangles reversed")

# An existing indexed triangle mesh can also be checked directly.
checked = check_shell(shell.vertices, shell.triangles)
assert checked.watertight and not checked.flipped.any()
```

- A synchronized pair contributes two sources in graph order. A single `TrimMesh` contributes one. Only sources sharing the **same vertex array** share indices automatically. Independent arrays stay separate even at identical coordinates. Failed pairs and truncated meshes raise `ValueError`.
- Triangle rows stay in source order. For row `i`, `shell.sources[i]`, `shell.charts[i]`, `shell.regions[i]` and `shell.uv[i]` identify the original surface and its three parameter addresses. Reversals reorder the UVs too. `shell.vertex_maps[k]` maps source `k`'s vertex IDs to the assembled table.
- When every source provides positional `error_bounds`, the shell and solid keep them in face order. A changed triangle gains its maximum corner displacement, which bounds the change at every barycentric address. `shell.error_bound` includes these join shifts. This still refers to the retained UV polygons.
- Complete `normal_bounds` tables carry through to shells and solids. A join that moves a vertex can rotate its facets. The affected bounds increase by the corresponding angles and can exceed the original tolerance. Recheck `shell.normal_bound` after sewing.
- When all sources include `crease_edges`, `assemble_shell` maps them through `vertex_maps` and merges duplicate pairs at joins. `solid.crease_edges` uses the same undirected IDs. Joins themselves do not add crease tags. With incomplete metadata or raw `check_shell` inputs the table is `None`.
- If every input includes `corner_normals`, shell assembly carries them forward. Reversing a face reverses the corner order and negates the normals. `classify_solid` applies the same rule to inward-facing cavity boundaries. Mixed inputs with and without normals give `shell.corner_normals = None`.
- Inspect `boundary_edges` even when `issues` is empty. An open sheet can be a valid manifold. On orientable manifolds each `boundary_loops` entry repeats its starting ID. On invalid topology use `issue.reason`, `issue.vertices` and `issue.faces` to locate the defect.
- Open components keep their first triangle's orientation. Closed components with reliable volume are oriented independently toward positive volume. **Watertightness is a local mesh check.** Check [interference](#check-shell-interference) separately before interpreting volume. The reported volume is for the triangles and depends on tessellation accuracy.

For independent meshes with matching boundary samples, pass explicit vertex chains in corresponding order. Here a copy of the lid has its own table but still uses the same rim numbering.

```python
from dataclasses import replace

separate_lid = replace(pair.second, vertices=pair.second.vertices.copy())
assert len(assemble_shell(pair.first, separate_lid).components) == 2
joined = assemble_shell(
    pair.first, separate_lid,
    joins=[((0, rim.vertices), (1, rim.vertices))],
    tolerance=0,
)
assert joined.watertight and joined.max_join_gap == 0
```

Each chain must follow free edges on its source. The two chains must have the same number of samples. The model-space `tolerance` (default `1e-8`) limits the diameter of every group of joined vertices, including indirect matches. The first vertex in input table order supplies the position. To generate a common sampling for two intersecting surfaces, use `synchronize_trims` first.

[See the shell diagnostics, winding tests and volume measurements](research/connected-cages/shell.md)

## Check shell interference

`shell_intersections(shell)` looks for unexpected contact anywhere in the assembled triangles. It checks within each component and between components. For two independent shells, `shell_intersections(a, b)` checks only pairs with one triangle from each input.

```python
from mesh_surf import shell_intersections

# Continue with the capped bowl.
result = shell_intersections(shell)
assert result.clear

# Move one tip of a square bipyramid through its far side.
vertices = [
    [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    [0, 0, 2], [1.5, 0, 1],
]
faces = [[i, (i + 1) % 4, tip] for tip in (4, 5) for i in range(4)]
folded = check_shell(vertices, faces)
assert folded.watertight
result = shell_intersections(folded)
assert not result.clear and len(result.contacts) == 3
for hit in result.contacts:
    print(hit.faces, hit.kind, hit.points)
```

- A `crossing` runs through both triangle interiors. A `touch` is a point or a segment along a boundary. An `overlap` gives the vertices of a coplanar polygon. The coordinates are in model space. `hit.faces` and `hit.components` give the two triangle rows and component IDs.
- Within a shell, contact confined to an indexed shared vertex or edge is expected. A pair that overlaps beyond that feature still appears, with the common IDs in `hit.shared_vertices`. Distinct reports have independent IDs even at identical positions.
- `clear` requires a complete search with no contacts or `unresolved` pairs. Overlapping boxes involving degenerate faces remain unresolved. `max_pairs` defaults to 2,000,000 candidate triangle pairs. If `truncated` is true, raise the limit to continue with a larger search. `pairs_checked` counts candidates and `exact_pairs` counts those sent to exact arithmetic.

The check uses the stored triangles without a clearance tolerance. Small gaps in the triangulation can differ from gaps on the original splines. A nested shell can be completely inside another with no boundary contact. Use [solid classification](#classify-solids-and-cavities) to determine enclosure. Use the [spline queries](#find-contacts-and-self-intersections) to investigate the original surfaces.

[See contact examples, the rim repair and performance measurements](research/connected-cages/interference.md)

## Classify solids and cavities

`classify_solid(shell)` checks a `ShellReport` from `check_shell` or `assemble_shell` and assigns each closed boundary to its nearest enclosing component. It runs the interference check internally. The **even–odd fill rule** treats the outermost boundary as material, its children as cavities, and islands inside those cavities as separate bodies. Classify independent nested parts separately if both should retain their full volumes.

This example builds three concentric cubes with side lengths 10, 6 and 2.

```python
import numpy as np
from mesh_surf import check_shell, classify_solid

corners = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
quads = np.array([
    [0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4],
    [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6],
])
faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
points = np.vstack([radius * corners for radius in (5, 3, 1)])
triangles = np.vstack([faces + offset for offset in (0, 8, 16)])

solid = classify_solid(check_shell(points, triangles))
if not solid.valid:
    raise RuntimeError(solid.reason)
assert [b.parent for b in solid.boundaries] == [None, 0, 1]
assert [b.signed_volume for b in solid.boundaries] == [1000, -216, 8]
assert [body.volume for body in solid.bodies] == [784, 8]
assert solid.volume == 792
```

- `boundaries` follows the input component order. Each entry gives its `parent`, `children`, `depth`, `cavity` flag and signed enclosed volume. Each body lists its `outer` component and immediate `cavities` by ID.
- Use `solid.vertices` and `solid.triangles` for normals pointing out of material, including into cavities. `solid.flipped` marks rows reversed **relative to the checked shell**. The same permutation applies to `solid.uv`. Row numbers still index `solid.shell.sources`, `charts` and `regions`. The input stays unchanged.
- An open or defective shell, unexpected contact or incomplete check withholds the entire classification. Inspect `solid.reason`, `solid.shell.issues`, `solid.shell.boundary_edges` and, if available, `solid.intersections`. A `pair_limit` result means the interference check exceeded `max_pairs` (default 2,000,000).
- Volumes are in cubed model units for the supplied triangles. The calculation subtracts cavities before rounding, so thin walls can retain more accuracy than a sum of the displayed boundary volumes. Refine the tessellation to check convergence to the spline volume.

[See cross sections, numerical checks and timings](research/connected-cages/solid.md)

## Solid mass properties

`solid_mass_properties(solid, density=1.0)` requires a successful classification and a positive mass per cubed model unit. Its `mass` and read-only XYZ `centroid` describe the triangle solid. The signed tetrahedron sum includes voids and islands. It uses exact fractions for the stored binary coordinates until conversion of the result to floats. Refine the source mesh to assess geometric error.

`inertia` is a read-only symmetric 3×3 tensor about the mass centroid in model axes. Units are mass times squared model length. Off-diagonal entries use the negative product of inertia convention. Centralization and cavity subtraction happen before rounding. An unrepresentable mass or diagonal inertia raises `ArithmeticError`.

Set `body=i` to measure only `solid.bodies[i]`. This index selects its outer boundary and immediate cavities. Islands enclosed by those cavities have their own body indices.

A vector of positive densities follows `solid.bodies` order, even if selecting an individual body. For the nested cubes above the surrounding wall has volume 784 and the island has volume 8.

```python
from mesh_surf import solid_mass_properties

part = solid_mass_properties(solid, density=[1.0, 3.0])
assert part.mass == 808
print(part.centroid, part.inertia)
```

`part.inertia_about(point)` shifts the tensor to an XYZ point in the same axes. `part.axis_moment(direction, point=point)` returns the scalar moment about the line through that point. Omit `point` for the centroidal line. The direction can have any nonzero length. Both methods reuse unrounded moments.

`part.principal()` gives ascending centroidal `moments` and corresponding unit `axes` as right-handed columns. Check `isolated` before using an axis for alignment. Repeated or closely spaced moments allow an arbitrary basis within their eigenspace. `relative_gap` defaults to 1e-10 of the largest moment with a machine precision floor. The eigensolver uses the rounded tensor.

Use `combine_mass_properties(*parts)` for separately computed parts in a common model frame. This adds every contribution, including overlaps. For a geometric union, resolve intersections before measuring. Subassemblies retain their unrounded moment sums.

`part.placed(rotation=R, translation=t)` returns a new result for the placement `x' = R x + t`. Coordinates are column vectors. An orthogonal 3×3 matrix may also mirror a part. Omitted arguments default to the identity and zero. Scaling and shear require a new integration.

## Thin sheet mass properties

`facet_mass_properties(mesh, density=1.0)` integrates mass per **squared** model unit. Use a completed trim mesh, a shell without reported issues (open sheets are allowed) or a valid solid. Each triangle contributes positive area even at a cavity wall. The calculation uses stored triangle coordinates and floating-point facet areas, with exact barycentric moments for those weights. Overlapping sheets count separately. The result supports the same tensor, placement and assembly operations.

Supply one positive density per triangle to assign materials. On an assembled shell with source labels, `density=np.asarray(materials)[shell.sources]` maps a table of source densities into face order. Provide the resulting array to `facet_mass_properties(shell, density=density)`.

[Cylinder comparison and moment formulas](research/connected-cages/mass.md)

## Query points and signed distances

Use `query_solid(solid, points)` after `classify_solid`. The report reuses its search tree across calls. For example, sample the three cubes above along their common X axis.

```python
from mesh_surf import query_solid

samples = np.array([[0.5, 0, 0], [1.5, 0, 0], [3, 0, 0], [6, 0, 0]])
hit = query_solid(solid, samples)
assert hit.location.tolist() == ["material", "void", "boundary", "exterior"]
np.testing.assert_allclose(hit.signed_distance, [-0.5, 0.5, 0, 1])

corners = solid.vertices[solid.triangles[hit.faces]]
reconstructed = np.einsum("ij,ijk->ik", hit.barycentric, corners)
np.testing.assert_allclose(reconstructed, hit.closest, atol=1e-14)
```

- Pass a finite XYZ point or an array of shape `(..., 3)`. The read-only `SolidQuery` arrays preserve the leading dimensions, including empty batches. A single point gives zero-dimensional arrays for scalar fields.
- With complete positional `error_bounds`, `hit.source_distance_bounds[..., 0:2]` gives numerical lower and upper bounds for **unsigned** distance to the retained spline images. The nearest triangle supplies an upper witness. The query checks competing facets using the largest position error in each spatial subtree, so an unrelated distant face with a loose bound can be excluded. The field is `None` without coverage. This makes no inside or outside claim about the original splines or the untraced cut.
- Distances in model units are negative in material and positive in an enclosed void or the exterior. Only points on a stored triangle count as boundary. There is no snapping tolerance.
- `hit.facet_normals` gives the selected triangle's outward direction, including cavity orientation. If angular bounds are available, `hit.source_normal_bounds` gives the maximum angular deviation allowed at that triangle's UV addresses in radians. This refers to the selected facet even at a tie. A closest point on the spline can belong to another face.
- `closest` gives the nearest XYZ position. `faces` and `components` identify its triangle row and boundary component. Exact ties use the lowest triangle row. The three `barycentric` weights follow the corner order in `solid.triangles`, including reversed cavities.
- With `assemble_shell`, `sources`, `charts`, `regions` and `uv` identify the source of the chosen triangle. A panel uses chart `-1`. These four fields are `None` for a raw `check_shell` mesh. The UV interpolates triangle corners and gives a starting point for projection onto the original spline. Evaluating the spline there can move the point.

[See the query validation and projection accuracy](research/connected-cages/queries.md)

## Project points onto trimmed splines

Use `project_trimmed(views, points)` for an unsigned closest-point estimate on the original splines. It accepts a single `TrimmedSurface` or several views, including open sheets. A solid query can supply extra starting UVs. This example uses the [synchronized bowl and lid](#synchronize-two-trim-boundaries) in assembly order.

```python
from mesh_surf import classify_solid, project_trimmed, query_solid

body = classify_solid(assemble_shell(pair))
probes = np.array([[0.54, 0.56, -0.1], [0.5, 0.5, 0.05]])
seed = query_solid(body, probes)
result = project_trimmed(pair.views, probes, seed=seed, tolerance=1e-12)
if not result.converged.all():
    raise RuntimeError(result.residual)
assert result.sources.tolist() == [0, 1]
for i, source in enumerate(result.sources):
    face = pair.views[source]  # Both faces are panels here.
    np.testing.assert_allclose(face.point(*result.uv[i]), result.closest[i], atol=1e-13)
```

- Pass finite points with shape `(..., 3)`. The read-only `TrimProjection` arrays preserve the leading dimensions. `closest` gives XYZ and `distance` is unsigned in model units. `sources`, `charts` (−1 on panels), `regions` and `uv` give native addresses. `on_boundary` flags natural boundaries and cuts. An uncut chart seam can be an interior crease.
- Use `pair.views` after synchronization. An optional `seed` must come from the same points and the same views in assembly order. The solver checks addresses and considers all selected faces, so the closest source may change. Rebuild stale trims after edits.
- `residual` measures the remaining feasible correction in the linearized surface, in model units. `converged` checks this against `tolerance` (default `1e-10`). `iterations` counts accepted steps for the winning start, up to `max_iterations` (default 24). A failed solve still returns an estimate. Check the flag before using it.
- The default search subdivides cells with widely varying tangents up to three times. Set `depth` to 0–4 to request uniform subdivision instead. Larger values cost more and can expose competing minima. This search supplies no global guarantee. It uses the retained UV polygons, so accuracy at cuts still depends on how finely the intersection was traced.

[Compare analytic projections, competing minima and trim accuracy](research/connected-cages/projection.md)

## Bound the closest distance across trimmed faces

A projection can be stationary on one part of the surface while a different part lies closer to the query. `project_trimmed_bounded` searches all retained regions and gives a numerical interval for the minimum unsigned distance. It works on open sheets too. Here the [bowl probes](#project-points-onto-trimmed-splines) reuse their optional mesh seed.

```python
from mesh_surf import project_trimmed_bounded

bounds = project_trimmed_bounded(
    pair.views, probes, seed=seed, distance_tolerance=1e-6, max_splits=128
)
if not bounds.resolved.all():
    raise RuntimeError(bounds.reason, bounds.gap)
assert (bounds.lower_bound <= bounds.distance).all()
assert (bounds.distance <= bounds.upper_bound).all()
assert (bounds.gap <= 1e-6).all()
```

- A `BoundedProjection` includes the same read-only arrays as `TrimProjection`. `distance` is the distance to the best point found. `gap` is `upper_bound - lower_bound` in model units. `resolved` means the gap met `distance_tolerance` (default `1e-6`). A small distance gap leaves scope for several equally close positions.
- `converged` still measures local stationarity. The local solver uses `tolerance` (default `1e-10`) and `max_iterations` (default 24) per start. The bounded search starts on the native cells, equivalent to `depth=0` in the local search. A zero split budget still performs this initial search.
- Each point has its own `max_splits` (default 256) and `max_depth` (default 24). `splits` counts cell subdivisions after initialization and `depth` gives the deepest level reached. The first limiting condition appears in `reason` as `tolerance`, `split_limit`, `depth_limit` or `precision_limit`. Inspect the remaining interval even when a limit stops the search.
- The interval is a floating-point estimate for the supplied spline data and stored trim polygons. It excludes errors already present in the controls, probes or cuts. The rounding margins do not provide a formal certificate.

[See the bounds, independent references and budget measurements](research/connected-cages/bounded.md)

## Measure small distances far from the origin

Both projection functions work in a separate local frame for each input surface. Use `distance` for clearance checks. Subtracting the returned `closest` point from the query can lose the clearance when both round to the same world XYZ.

```python
import numpy as np
from mesh_surf import SplinePanel, TrimmedSurface, intersection_graph, project_trimmed_bounded, surface_regions

origin = np.full(3, 2.0**40)
step = np.spacing(origin[0])
net = np.array([[[x, y, x / 2] for y in (0, 16)] for x in (0, 16)])
panel = SplinePanel(origin + step * net, degree=1)
tool = SplinePanel(origin + step * net - [0, 0, 2], degree=1)  # disjoint, keep the whole panel
regions = surface_regions(panel, intersection_graph(panel, tool))
face = TrimmedSurface(panel, regions, keep=0)
query = origin + step * np.array([5, 8, 3])
hit = project_trimmed_bounded(face, query, distance_tolerance=1e-12)

assert hit.resolved and hit.lower_bound > 0
np.testing.assert_allclose(hit.distance, step / np.sqrt(5))
np.testing.assert_array_equal(hit.closest, query)
```

In units of `step`, the perpendicular foot is `(5.2, 8, 2.6)`. It rounds to `(5, 8, 3)` when translated back. Keep the returned `uv` and source address to evaluate the surface again. For features smaller than the spacing of the input coordinates, build the model and queries near a shared local origin before converting them to floating point.

[Compare input rounding, solver error and world XYZ rounding](research/connected-cages/precision.md)

## Try a folded sheet with Catmull–Clark subdivision

```python
import numpy as np
from mesh_surf import MeshSurface

surface = MeshSurface(
    vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.8)],
    faces=[(0, 1, 2, 3), (1, 4, 2)],
)

# The quad and triangle share the edge from vertex 1 to vertex 2.
quad_side = (0, 1.0, 0.5)
tri_side = (1, 0.0, 0.5)
np.testing.assert_allclose(surface.normal(*quad_side), surface.normal(*tri_side), atol=1e-13)

surface.set_crease(1, 2)
np.testing.assert_allclose(surface.point(*quad_side), surface.point(*tri_side), atol=1e-13)
print(surface.normal(*quad_side))  # [0. 0. 1.]
print(surface.normal(*tri_side))   # approximately [-0.625, 0, 0.781]

# Insertion adds a control handle at its existing subdivision coefficient.
uv = [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)]
before, normals_before = surface.sample(0, uv)
handle = surface.insert_face_point(0)
after, normals_after = surface.sample(0, uv)
np.testing.assert_array_equal(after, before)
np.testing.assert_array_equal(normals_after, normals_before)

surface.set_control_point(handle, surface.control_points[handle] + [0, 0, 0.3])
edited, _ = surface.sample(0, uv)
print(edited[:, 2] - before[:, 2])  # local displacement after moving the handle
```

### Coordinates and editing

| Operation | Behavior |
| --- | --- |
| `point(face, u, v)`, `normal(face, u, v)` | Return a 3D position or oriented unit normal. Quad corners follow (0,0), (1,0), (1,1), (0,1). Triangle barycentric weights follow (1−u−v, u, v). |
| `sample(face, uv)` | Evaluate an array of shape (n, 2). Returns positions and unit normals as two arrays of shape (n, 3). |
| `set_control_point(id, xyz)` | Move a base vertex or inserted control to an absolute position. `control_points` returns a snapshot indexed by ID. |
| `insert_face_point(face)` | Activate a finer control at the face centroid of the base cage. |
| `insert_edge_point(a, b)` | Activate the shared subdivision edge point. Its position depends on adjacent faces for smooth edges and is the midpoint for sharp edges. |
| `set_crease(a, b, sharp=True)` | Select a sharp edge. Pass `False` to restore a smooth interior join. The constructor also accepts `creases=[(a, b), ...]`. |
| `refined()` | Materialize one full subdivision step as an independent, editable all-quad cage. It includes existing handle displacements and propagates sharp edges. |

Insertion activates one coefficient of the next subdivision level. Its initial displacement is zero, so its entire surface and normals are preserved. Moving it applies a local displacement with the support of that finer basis function. Later edits to the coarse cage carry the displacement along. Repeating an insertion returns the same ID. The original face IDs and parameter coordinates stay valid.

Insertion sites are cage edges and face centers. For finer placement, call `refined()` and insert on the resulting cage. To address the same location across a refinement, use a corner chart. In `surface.point(f, s, t, corner=i)` the unit square runs from vertex *i* through its outgoing edge midpoint, the face center and its incoming edge midpoint. This equals `surface.refined().point(surface.child_face(f, i), s, t)` to floating-point precision. The same chart convention applies to normals and batch sampling.

### Continuity and input

- Use consistently wound manifold faces, with one connected fan per vertex and at most two faces per edge. Open boundaries and disconnected components are supported.
- Smooth regular regions are C². An ordinary smooth extraordinary vertex has a common tangent plane under the usual nondegeneracy conditions. The face coordinates can be singular there. The evaluator uses the subdivision limit for its position and a characteristic tangent plane for its normal.
- A crease preserves a common position and admits a separate normal on each side. Select the face on the desired side. Boundary edges use the cubic crease rule. A vertex with two sharp incident edges follows that curve. Three or more sharp edges pin the vertex. An isolated sharp edge tapers at its interior endpoint.
- The first version has fixed cubic subdivision rules. Surface quality depends on the placement of cage vertices, especially at high-valence crease junctions. A collapsed tangent plane raises `ValueError` when a normal is requested. Positions can still be evaluated on degenerate geometry.

### Evaluation costs

The first query builds one quad level in linear time in the cage size. Regular regions then use a cached 4×4 control net with analytic basis derivatives. Near extraordinary vertices, evaluation follows the requested child and subdivides its local one-ring. Exact vertex queries use the local subdivision matrix. Evaluation depth depends on parameter distance from an extraordinary vertex. Batch queries group samples by patch for NumPy evaluation.

Cage position edits reuse the connectivity and subdivision masks. They invalidate geometric patch caches, and the next query refreshes the first level. Inserting a handle alone leaves those caches valid.

Run the tests from the repository root with `python -m unittest discover -s tests -v`.

The construction follows Catmull and Clark’s subdivision rules and uses the subdivision-invariance principle for both evaluation and control insertion. [Catmull & Clark, 1978](https://doi.org/10.1016/0010-4485(78)90110-0) · [Stam, 1998](https://doi.org/10.1145/280814.280945)
