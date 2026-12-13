"""Reproduce enclosure widths and work on rational and polynomial surfaces."""

import argparse

import numpy as np
from area import cylinder
from creases import whole

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    surface_area,
    surface_centroid,
    surface_inertia,
)


def quadrature(s, n):
    """Independent product Gauss rule on each chart quadrant."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    axis = np.concatenate(((nodes + 1) / 4, (nodes + 3) / 4))
    w = np.tile(weights / 4, 2)
    xyz = []
    masses = []
    for face in range(len(s.faces)):
        for chart in s.charts(face):
            f = s.derivatives(chart, axis[:, None], axis[None, :])
            xyz.append(f.point.reshape(-1, 3))
            jacobian = np.linalg.norm(np.cross(f.du, f.dv), axis=-1)
            masses.append((jacobian * np.outer(w, w)).ravel())
    p, a = np.vstack(xyz), np.concatenate(masses)
    center = a @ p / a.sum()
    q = (p - center).T @ ((p - center) * a[:, None])
    return a.sum(), center, np.eye(3) * q.trace() - q


def mixed_audit():
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
        corner_rule="g2",
    )
    before = quadrature(s, 12)
    handle = s.set_crease(1, 2)
    for x, y in zip(before, quadrature(s, 12), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)
    s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.05])
    s.set_weight(handle, 1.2)
    exact = quadrature(s, 24)
    coarse = quadrature(s, 16)
    for x, y in zip(exact, coarse, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
    results = [
        surface_area(s, method="centered", area_tolerance=0.05),
        surface_centroid(s, tolerance=0.05),
        surface_inertia(s, tolerance=0.05),
    ]
    for r, target in zip(results, exact, strict=True):
        assert r.converged and r.error_interval(target)[0] == 0
        print(type(r).__name__, r.elements_checked, r.width)


def audit():
    mixed_audit()
    arc = cylinder()
    # Area density 1+u on a trapezoid with a non-constant parameter Jacobian.
    affine = SplinePanel([[[i, j * (1 + i), 0] for j in range(2)] for i in range(2)], degree=1)
    for s in (affine, whole(affine)):
        r = surface_area(s, method="centered")
        assert r.lower <= 1.5 <= r.upper and r.width < 1e-9
    for name, s, policy, tol in [
        ("arc", arc, "directional", 0.01),
        ("trim", whole(arc), "quarters", 0.1),
    ]:
        counts = []
        for method in ("range", "centered"):
            r = surface_area(s, method=method, subdivision=policy, max_depth=14, area_tolerance=tol)
            assert r.lower <= np.pi / 2 <= r.upper and r.converged
            counts.append(r.elements_checked)
            print(name, method, r.elements_checked, format(r.width, ".8g"))
        assert counts[1] < counts[0]
    for view in (arc, whole(arc)):
        for policy in ("quarters", "directional"):
            c = surface_centroid(view, tolerance=0.01, subdivision=policy, max_elements=5000)
            assert c.converged and c.error_interval([2 / np.pi, 2 / np.pi, 0.5])[0] == 0
            print("centroid", policy, c.elements_checked, c.width)
    widths = []
    for d in range(2, 6):
        r = surface_area(arc, method="centered", max_depth=d, area_tolerance=1e-12)
        assert r.lower <= np.pi / 2 <= r.upper
        widths.append(r.width)
        print("quarters", d, format(r.width, ".8g"))
    assert widths[-1] * 12 < widths[-3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
