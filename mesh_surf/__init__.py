"""Editable mesh and locally refined spline surfaces."""

from ._coincidence import CoincidentRegion
from ._diagnostics import SurfaceDiagnostics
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
    "IntersectionCurve",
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
    "intersections",
    "singular_intersections",
    "spatial_bounds",
    "trace_intersections",
]
