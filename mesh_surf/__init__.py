"""Editable mesh and locally refined spline surfaces."""

from ._diagnostics import SurfaceDiagnostics
from ._intersect import Contact, IntersectionReport, SurfaceSite, intersections
from ._regions import RegionCheck, RegionIssue
from ._spatial import SurfaceBox, spatial_bounds
from ._trace import IntersectionCurve, TraceIssue, TraceReport, trace_intersections
from .panel import RefinementError, SplinePanel
from .spline_mesh import SplineMesh
from .surface import MeshSurface

__all__ = [
    "Contact",
    "IntersectionCurve",
    "IntersectionReport",
    "MeshSurface",
    "RefinementError",
    "RegionCheck",
    "RegionIssue",
    "SplineMesh",
    "SplinePanel",
    "SurfaceBox",
    "SurfaceDiagnostics",
    "SurfaceSite",
    "TraceIssue",
    "TraceReport",
    "intersections",
    "spatial_bounds",
    "trace_intersections",
]
