"""Reconstruction and sensitivity audit for rational control influences."""

import argparse
from time import perf_counter

import numpy as np
from verify import cube

from mesh_surf import SplineMesh, SplinePanel, normal_jacobian, weight_derivatives


def audit():
    rng = np.random.default_rng(82)
    panel = SplinePanel(
        rng.normal(size=(8, 7, 3)), weights=rng.uniform(0.5, 2, (8, 7)), degree=(3, 2)
    )
    panel.plan_insertion(0.43, 0.61).apply()
    surfaces = [("panel", panel, ())]
    for rule in ("cubic", "regular", "g2"):
        s = SplineMesh(*cube(), weights=np.linspace(0.8, 1.2, 8), corner_rule=rule)
        s.insert_segment(0, "u", 0.47, continuity=0)
        s.insert_vertex_point(0)
        s.insert_edge_point(0, 1)
        s.set_crease(0, 1)
        surfaces.append((rule, s, (0,)))
    uv = rng.uniform(0.01, 0.99, (64, 2))
    uv[:4] = [(0.47, 0.5), (0.5, 0.5), (0.09, 0.11), (0.7, 0.0)]
    for name, s, prefix in surfaces:
        worst = np.zeros(3)
        start = perf_counter()
        rows = [s.basis_derivatives(*prefix, *x, side="-+") for x in uv]
        elapsed = perf_counter() - start
        p = s.control_points
        for x, jet in zip(uv, rows):
            site = (*prefix, *x)
            values = np.asarray(list(jet.values())).T
            error = values @ np.array([p[i] for i in jet]) - s.derivatives(*site, side="-+")
            dn = sum(normal_jacobian(s, *site, side="-+").values())
            dw = np.sum(list(weight_derivatives(s, *site, side="-+").values()), axis=0)
            worst = np.maximum(worst, [abs(z).max() for z in (error, dn, dw)])
        print(name, *(f"{x:.3g}" for x in worst), f"{elapsed * 1e6 / len(uv):.0f} us/site")
        assert worst.max() < 1e-9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
