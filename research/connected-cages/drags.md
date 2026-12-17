# Reusing geometry during an interactive edit

Run `python research/connected-cages/drags.py --audit --benchmark` with
the package installed. The audit checks geometry and work counts. Timing
is optional. Use the same CPU and NumPy configuration for comparisons.

## Choosing a snapshot

| Question | Reusable object | Work that still happens |
| --- | --- | --- |
| Which parts can collide with a local drag? | `CollisionIndex(surface)` | Moving endpoints, broad-phase traversal and pair refinement |
| Is this turn or projected area acceptable? | `MotionIndex(surface)` | Numerical enclosures, any changed trial field and adaptive subdivisions |
| How strongly will a translation affect each sample? | `InfluenceField(surface, ids)` | Evaluation on the selected UV grids |

Use the same starting revision for a series of plans. A committed
change invalidates all three objects. Rebuild before the next drag.
The motion index retains one source partition and the most recent
trial field. Call `clear()` to release them. A collision index stores
native cells across its chart selection. Adaptive descendants remain
local to a query.

```python
from mesh_surf import CollisionIndex, MotionIndex, plan_control_moves

def previews(surface, handle, offsets):
    # The stationary part of the surface must already have been checked.
    geometry = CollisionIndex(surface)
    motion = MotionIndex(surface)
    for xyz in offsets:
        plan = plan_control_moves(surface, {handle: xyz}, relative=True)
        orientation = plan.check_motion(motion_index=motion)
        if orientation.clear:
            contact = plan.check_collisions(
                affected_only=True, self_index=geometry, include_neighbors=True
            )
            if contact.clear:
                yield plan, orientation, contact
```

Choose a single accepted preview and call
`plan.apply(guard=orientation, collision_guard=contact)` after the loop.
The caller chooses any additional design limits. A full self-contact
query is still needed when stationary geometry has unknown status.
The local checks use numerical bounds and can remain inconclusive.

## Work and timing

On each weighted quadratic panel, a single interior handle moves
vertically. The support contains nine native cells. With neighbor tests
enabled, the direct and indexed paths both clear after 61 pair checks.
A separate timing run uses the default neighbor exclusion. The rows
below give milliseconds on one Linux worker with one OpenBLAS thread.
The build column measures one construction after warming the surface.
The other columns give median query times over eight new previews
per path. The order alternates to reduce systematic timing bias.

| Control grid | Native cells | Index build | Direct check | Indexed check |
| --- | ---: | ---: | ---: | ---: |
| 8 × 8 | 36 | 2.62 | 3.96 | 2.14 |
| 16 × 16 | 196 | 35.07 | 14.56 | 2.53 |
| 32 × 32 | 900 | 63.18 | 69.70 | 2.58 |

Building an index for a single edit may cost more than the time saved.
The timings depend on the hardware, geometry, requested tolerances
and contact density. The result on these grids gives no constant-time
guarantee for large or folded models.

## Mixed faces

The audit moves a handle in both directions on the
[weighted triangle example](nested.md). Each trial reuses three
source rectangles and compares cached and direct motion reports.
When a previously dormant nested edit creates extra cells, the
collision query includes fixed siblings in the rebuilt sectors.
It compares the remaining moving cells against the stationary tree.

The sensitivity test translates a base control and a nested control
together. At samples in all three charts, the analytic group normal
Jacobian agrees with a centered finite difference. Limiting spokes
at an exact cubic pole require explicit opt-in.
