"""Compare joint refinement with three individual spline queries."""

import argparse

import numpy as np
from area import cylinder
from creases import whole
from mass import reference

from mesh_surf import (
    surface_area,
    surface_centroid,
    surface_inertia,
    surface_properties,
)


def audit():
    arc = cylinder()
    exact = reference()
    for name, s in (("panel", arc), ("trim", whole(arc))):
        for policy in ("quarters", "directional"):
            options = {"max_depth": 12, "subdivision": policy}
            tol = 0.01
            joint = surface_properties(
                s, area_tolerance=tol, centroid_tolerance=tol, inertia_tolerance=tol, **options
            )
            assert joint.converged
            separate = (
                surface_area(s, method="centered", area_tolerance=tol, **options),
                surface_centroid(s, tolerance=tol, **options),
                surface_inertia(s, tolerance=tol, **options),
            )
            for r, p, t in zip(
                separate, (joint.area, joint.centroid, joint.inertia), exact, strict=True
            ):
                assert r.converged and p.converged
                assert r.error_interval(t)[0] == p.error_interval(t)[0] == 0.0
                assert np.max(p.upper - p.lower) <= tol
            total = sum(r.elements_checked for r in separate)
            print(name, policy, total, joint.elements_checked)
            assert joint.elements_checked < total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
