"""Check angular and area bounds on an exact rational cylinder and an extrusion."""

import argparse

import numpy as np
from creases import whole
from isolation import circle, graph

from mesh_surf import SplinePanel, normal_cone, surface_area


def cylinder():
    # Degree-elevate a rational quadratic arc in homogeneous coordinates.
    w = np.sqrt(0.5)
    a, b, c = np.array([[1, 0, 1], [w, w, w], [0, 1, 1]])
    arc = np.array([a, (a + 2 * b) / 3, (2 * b + c) / 3, c])
    p = np.empty((4, 4, 3))
    p[:, :, :2] = (arc[:, :2] / arc[:, 2:])[:, None, :]
    p[:, :, 2] = np.arange(4) / 3
    return SplinePanel(p, weights=np.broadcast_to(arc[:, 2, None], (4, 4)))


def compare(name, s, target, depth, exact=None):
    for policy in ("quarters", "directional"):
        r = surface_area(s, area_tolerance=target, max_depth=depth, subdivision=policy)
        assert r.converged and r.width <= target, (name, r)
        if exact is not None:
            assert r.lower <= exact <= r.upper
        print(
            f"{name} {target} {policy} {r.elements_checked} elements [{r.lower:.8f}, {r.upper:.8f}]"
        )


def audit():
    s = cylinder()
    compare("cylinder", s, 0.1, 10, np.pi / 2)
    compare("bowl", graph(circle(0.33, 0.67, 0) + 0.1), 0.1, 10)
    strip = whole(
        SplinePanel(
            [[[i / 2, y, z] for y in (0, 1)] for i, z in enumerate((0, 1, 0))], degree=(2, 1)
        )
    )
    for target in (0.15, 0.02):
        compare("extrusion", strip, target, 16, np.sqrt(5) / 2 + np.arcsinh(2) / 4)
    view = whole(s)
    compare("trim cylinder", view, 0.3, 12, np.pi / 2)
    cone = normal_cone(s, max_depth=4, target_angle=0.9)
    assert np.pi / 4 <= cone.half_angle <= 0.9
    m = view.tessellate(chord_tolerance=0.1, bound_normals=True, normal_tolerance=0.15)
    assert not m.truncated and m.normal_bound <= 0.15
    print(f"bounded cylinder {len(m.triangles)} facets {m.normal_bound:.8g} radians")
    a = surface_area(s, subdivision="directional", area_tolerance=0.01, max_depth=12)
    for chord in (1.0, 0.1, 0.01, 0.001):
        m = view.tessellate(chord_tolerance=chord)
        lo, hi = a.error_interval(m.facet_area)
        assert lo <= abs(np.pi / 2 - m.facet_area) <= hi
        print(f"chord {chord} area {m.facet_area:.8g} error [{lo:.8g}, {hi:.8g}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
