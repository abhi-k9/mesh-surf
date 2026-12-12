"""Editable mesh and locally refined spline surfaces."""

from ._coincidence import CoincidentRegion
from ._diagnostics import SurfaceDiagnostics
from ._graph import (
    EdgeEnd,
    IntersectionEdge,
    IntersectionGraph,
    IntersectionNode,
    intersection_graph,
)
from ._intersect import Contact, IntersectionReport, SurfaceSite, intersections
from ._regions import RegionCheck, RegionIssue
from ._singular import SingularReport, singular_intersections
from ._spatial import SurfaceBox, spatial_bounds
from ._tangency import SingularPoint
from ._trace import IntersectionCurve, TraceIssue, TraceReport, trace_intersections
from .panel import RefinementError, SplinePanel
from .spline_mesh import SplineMesh
from .surface import MeshSurface

__all__ = [
    "CoincidentRegion",
    "Contact",
    "EdgeEnd",
    "IntersectionCurve",
    "IntersectionEdge",
    "IntersectionGraph",
    "IntersectionNode",
    "IntersectionReport",
    "MeshSurface",
    "RefinementError",
    "RegionCheck",
    "RegionIssue",
    "SingularPoint",
    "SingularReport",
    "SplineMesh",
    "SplinePanel",
    "SurfaceBox",
    "SurfaceDiagnostics",
    "SurfaceSite",
    "TraceIssue",
    "TraceReport",
    "intersection_graph",
    "intersections",
    "singular_intersections",
    "spatial_bounds",
    "trace_intersections",
]
