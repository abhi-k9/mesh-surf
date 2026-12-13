"""Reproduce enclosure widths and work on rational and polynomial surfaces."""

import argparse

import numpy as np
from area import cylinder
from creases import whole

from mesh_surf import SplinePanel, surface_area, surface_centroid


def audit():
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
