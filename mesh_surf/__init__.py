"""Editable mesh and locally refined spline surfaces."""

from ._area import AreaBounds, surface_area, surface_centroid, surface_inertia
from ._basis_jet import BasisDerivatives
from ._bezier import SurfaceFrame, TangentFrame
from ._bounded_projection import BoundedProjection, project_trimmed_bounded
from ._centroid import CentroidBounds
from ._chart_edit import ChartEditPlan
from ._clearance import ClearanceBounds
from ._coincidence import CoincidentRegion
from ._collision_limit import CollisionLimit
from ._collision_witness import CollisionWitness
from ._collisions import CollisionCheck, CollisionIndex, CollisionIssue
from ._diagnostics import SurfaceDiagnostics
from ._fit_properties import PropertyMesh, PropertyPass, tessellate_to_properties
from ._graph import (
    EdgeEnd,
    IntersectionEdge,
    IntersectionGraph,
    IntersectionNode,
    intersection_graph,
)
from ._inertia_bounds import InertiaBounds, PrincipalBounds
from ._influence import InfluenceDerivatives, InfluenceField
from ._intersect import Contact, IntersectionReport, SurfaceSite, intersections
from ._jet_editor import ControlConstraint, JetConstraint, JetEditor, SiteEditor
from ._mass import (
    MassProperties,
    PrincipalInertia,
    combine_mass_properties,
    facet_mass_properties,
    solid_mass_properties,
)
from ._motion import FoldSample
from ._motion_bounds import (
    LimitedMove,
    MotionCheck,
    MotionIndex,
    MotionIssue,
    MotionWitness,
)
from ._move import (
    PointEditor,
    PointMove,
    plan_control_moves,
    plan_point_move,
    plan_point_moves,
)
from ._normal_cone import NormalCone, normal_cone, normal_cones
from ._paired import TrimSyncIssue
from ._partition import (
    BoundaryLoop,
    BoundarySpan,
    PartitionIssue,
    RegionPiece,
    SurfaceRegion,
    SurfaceRegionReport,
    surface_regions,
)
from ._project_trim import TrimProjection, project_trimmed
from ._properties import (
    FacetCheck,
    FacetDiscrepancy,
    IntegrationCells,
    IntegrationWork,
    SurfaceIntegration,
    SurfaceProperties,
    surface_properties,
)
from ._regions import RegionCheck, RegionIssue
from ._scalar import ScalarBounds
from ._selection import (
    TranslationExtrema,
    TranslationLimits,
    TranslationResponse,
    TranslationSites,
)
from ._sensitivity import normal_jacobian, normal_weight_derivatives, weight_derivatives
from ._shell import ShellComponent, ShellReport, assemble_shell, check_shell
from ._shell_intersect import ShellContact, ShellIntersectionReport, shell_intersections
from ._shell_topology import ShellIssue
from ._singular import SingularReport, singular_intersections
from ._solid import SolidBody, SolidBoundary, SolidReport, classify_solid
from ._solid_query import SolidQuery, query_solid
from ._spatial import SurfaceBox, spatial_bounds
from ._strain import SurfaceDeformation
from ._support import MoveWindow
from ._sync import TrimSeam, TrimSyncReport, synchronize_trims
from ._tangency import SingularPoint
from ._tessellate import TrimMesh
from ._trace import IntersectionCurve, TraceIssue, TraceReport, trace_intersections
from ._trim import TrimmedSurface
from .panel import RefinementError, SplinePanel
from .spline_mesh import CubicPole, SplineMesh
from .surface import MeshSurface

__all__ = [
    "AreaBounds",
    "BasisDerivatives",
    "BoundaryLoop",
    "BoundarySpan",
    "BoundedProjection",
    "CentroidBounds",
    "ChartEditPlan",
    "ClearanceBounds",
    "CoincidentRegion",
    "CollisionCheck",
    "CollisionIndex",
    "CollisionIssue",
    "CollisionLimit",
    "CollisionWitness",
    "Contact",
    "ControlConstraint",
    "CubicPole",
    "EdgeEnd",
    "FacetCheck",
    "FacetDiscrepancy",
    "FoldSample",
    "InertiaBounds",
    "InfluenceDerivatives",
    "InfluenceField",
    "IntegrationCells",
    "IntegrationWork",
    "IntersectionCurve",
    "IntersectionEdge",
    "IntersectionGraph",
    "IntersectionNode",
    "IntersectionReport",
    "JetConstraint",
    "JetEditor",
    "LimitedMove",
    "MassProperties",
    "MeshSurface",
    "MotionCheck",
    "MotionIndex",
    "MotionIssue",
    "MotionWitness",
    "MoveWindow",
    "NormalCone",
    "PartitionIssue",
    "PointEditor",
    "PointMove",
    "PrincipalBounds",
    "PrincipalInertia",
    "PropertyMesh",
    "PropertyPass",
    "RefinementError",
    "RegionCheck",
    "RegionIssue",
    "RegionPiece",
    "ScalarBounds",
    "ShellComponent",
    "ShellContact",
    "ShellIntersectionReport",
    "ShellIssue",
    "ShellReport",
    "SingularPoint",
    "SingularReport",
    "SiteEditor",
    "SolidBody",
    "SolidBoundary",
    "SolidQuery",
    "SolidReport",
    "SplineMesh",
    "SplinePanel",
    "SurfaceBox",
    "SurfaceDeformation",
    "SurfaceDiagnostics",
    "SurfaceFrame",
    "SurfaceIntegration",
    "SurfaceProperties",
    "SurfaceRegion",
    "SurfaceRegionReport",
    "SurfaceSite",
    "TangentFrame",
    "TraceIssue",
    "TraceReport",
    "TranslationExtrema",
    "TranslationLimits",
    "TranslationResponse",
    "TranslationSites",
    "TrimMesh",
    "TrimProjection",
    "TrimSeam",
    "TrimSyncIssue",
    "TrimSyncReport",
    "TrimmedSurface",
    "assemble_shell",
    "check_shell",
    "classify_solid",
    "combine_mass_properties",
    "facet_mass_properties",
    "intersection_graph",
    "intersections",
    "normal_cone",
    "normal_cones",
    "normal_jacobian",
    "normal_weight_derivatives",
    "plan_control_moves",
    "plan_point_move",
    "plan_point_moves",
    "project_trimmed",
    "project_trimmed_bounded",
    "query_solid",
    "shell_intersections",
    "singular_intersections",
    "solid_mass_properties",
    "spatial_bounds",
    "surface_area",
    "surface_centroid",
    "surface_inertia",
    "surface_properties",
    "surface_regions",
    "synchronize_trims",
    "tessellate_to_properties",
    "trace_intersections",
    "weight_derivatives",
]
