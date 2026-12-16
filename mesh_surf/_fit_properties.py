"""Select a trimmed tessellation against geometric mass-property limits."""

from dataclasses import dataclass

from ._properties import FacetCheck, SurfaceIntegration, _error_targets
from ._spatial import count
from ._tessellate import TrimMesh, _refine, check_angle, check_poles
from ._trace import _positive
from ._trim import TrimmedSurface


@dataclass(frozen=True)
class PropertyPass:
    """Physical comparison and incremental integration work for one candidate."""

    chord_tolerance: float
    triangles: int
    new_evaluations: int
    check: FacetCheck | None
    fallback_reason: str | None = None


@dataclass(frozen=True, eq=False)
class PropertyMesh:
    """Latest candidate plus the physical error decision when available."""

    mesh: TrimMesh
    check: FacetCheck | None
    chord_tolerance: float
    passes: int
    elements_checked: int
    reason: str | None
    history: tuple[PropertyPass, ...]

    @property
    def converged(self):
        return self.reason is None


def _next_chord(mesh, chord, strategy):
    target = chord * 0.25
    if strategy == "adaptive":
        # Angular refinement can already satisfy several tighter chord targets.
        # Step below the measured maximum so a new pass can change the mesh.
        residual = max(mesh.max_error, mesh.error_bound or 0.0)
        target = min(target, 0.5 * residual)
        if target <= mesh.max_vertex_error:
            return 0.0
    return target


def tessellate_to_properties(
    trim,
    *,
    chord_tolerance=1e-3,
    mass_tolerance=None,
    centroid_tolerance=None,
    inertia_tolerance=None,
    density=1.0,
    about=None,
    max_passes=6,
    max_triangles=200000,
    max_elements=100000,
    integration_depth=8,
    mesh_depth=10,
    subdivision="quarters",
    strategy="decisive",
    bounded=False,
    normals=False,
    normal_tolerance=None,
    bound_normals=False,
    allow_poles=False,
):
    """Tighten the chord target until all selected physical errors pass.

    Mesh depth is per tessellation pass. The integration budget spans the
    entire search. Adaptive search may defer a near-threshold comparison
    and test a finer mesh. A pass always requires all upper bounds.
    """
    if not isinstance(trim, TrimmedSurface):
        raise TypeError("expected a TrimmedSurface")
    if strategy not in ("decisive", "adaptive"):
        raise ValueError("strategy must be decisive or adaptive")
    targets = _error_targets(mass_tolerance, centroid_tolerance, inertia_tolerance)
    passes = count(max_passes, "max_passes")
    if not passes:
        raise ValueError("max_passes must be positive")
    chord = _positive(chord_tolerance, "chord_tolerance")
    check_poles(allow_poles, bound_normals)
    angle = check_angle(normal_tolerance, bound_normals)
    plan = SurfaceIntegration(trim, subdivision=subdivision)
    history = []
    mesh = None
    deferred = None
    depth = count(mesh_depth, "mesh_depth")
    limit = count(max_triangles, "max_triangles")
    for step in range(1, passes + 1):
        before = plan.work.elements_checked
        if mesh is None:
            mesh = trim.tessellate(
                chord_tolerance=chord,
                bounded=bounded,
                normals=normals,
                normal_tolerance=angle,
                bound_normals=bound_normals,
                allow_poles=allow_poles,
                conform_creases=True,
                max_depth=depth,
                max_triangles=limit,
            )
        else:
            # Keep the indexed UV partition, including all crease cuts.
            # Re-evaluate the error tests under the stricter target.
            trim._check()
            state = mesh.triangles, mesh.uv, mesh.charts, mesh.regions
            mesh = _refine(
                trim.surface,
                state,
                chord,
                depth,
                limit,
                conform_creases=True,
                bounded=bounded,
                normals=normals or angle is not None,
                normal_tolerance=angle,
                bound_normals=bound_normals,
                allow_poles=allow_poles,
            )
        check = None
        fallback = None
        if mesh.truncated and deferred is not None:
            # A speculative cut must not throw away a viable coarser sheet.
            fallback = "mesh_" + mesh.reason
            mesh, chord = deferred
        deferred = None
        next_chord = _next_chord(mesh, chord, strategy)
        if mesh.truncated:
            reason = "mesh_" + mesh.reason
        else:
            check = plan._compare(
                mesh,
                about,
                density,
                targets,
                integration_depth,
                max_elements,
                allow_deferral=fallback is None
                and strategy == "adaptive"
                and step < passes
                and next_chord > 0,
            )
        history.append(
            PropertyPass(
                chord, len(mesh.triangles), plan.work.elements_checked - before, check, fallback
            )
        )
        if check is not None:
            if check.passed:
                reason = None
            elif check.reason == "deferred":
                deferred = mesh, chord
                chord = next_chord
                continue
            elif not check.decided:
                reason = "integration_" + check.reason
            elif fallback is not None:
                reason = fallback
            elif step == passes:
                reason = "pass_limit"
            elif next_chord == 0:
                reason = "chord_precision"
            else:
                chord = next_chord
                continue
        return PropertyMesh(
            mesh, check, chord, step, plan.work.elements_checked, reason, tuple(history)
        )
