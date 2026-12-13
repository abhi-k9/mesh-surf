"""Compare joint refinement with three individual spline queries."""

import argparse

import numpy as np
from area import cylinder
from creases import whole
from mass import reference

from mesh_surf import (
    SplinePanel,
    SurfaceIntegration,
    surface_area,
    surface_centroid,
    surface_inertia,
    surface_properties,
)


def edit_audit():
    s = SplinePanel([[[i, j, 0.0] for j in range(17)] for i in range(17)], degree=1)
    plan = SurfaceIntegration(s)
    initial = plan.measure()
    control = next(k for k, p in s.control_points.items() if np.array_equal(p, [8, 8, 0]))
    s.set_control_point(control, [8, 8, 0.2])
    touched = plan.refresh()
    refreshed = plan.measure()
    fresh = surface_properties(s)
    assert touched == 4 and fresh.elements_checked == initial.elements_checked == 256
    for k in ("area", "centroid", "inertia"):
        for end in ("lower", "upper"):
            np.testing.assert_allclose(
                getattr(getattr(refreshed, k), end), getattr(getattr(fresh, k), end), atol=1e-10
            )
    print("panel edit", touched, "refreshed", fresh.elements_checked, "fresh")
    plan = SurfaceIntegration(cylinder(), subdivision="directional")
    first = plan.measure(area_tolerance=0.01, max_elements=61)
    assert first.reason == "element_limit"
    second = plan.measure(area_tolerance=0.01, max_elements=150)
    assert first.elements_checked + plan.work.new_evaluations == second.elements_checked
    assert second.converged
    print("resume", first.elements_checked, plan.work.new_evaluations, second.elements_checked)
    plan.measure(about=[1, 0, 0], density=3)
    assert plan.work.new_evaluations == 0


def audit():
    edit_audit()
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
