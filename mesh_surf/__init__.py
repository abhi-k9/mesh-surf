"""Editable mesh and locally refined spline surfaces."""

from ._diagnostics import SurfaceDiagnostics
from ._intersect import Contact, IntersectionReport, SurfaceSite, intersections
from ._regions import RegionCheck, RegionIssue
from ._spatial import SurfaceBox, spatial_bounds
from .panel import RefinementError, SplinePanel
from .spline_mesh import SplineMesh
from .surface import MeshSurface

__all__ = [
    "Contact",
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
    "intersections",
    "spatial_bounds",
]
