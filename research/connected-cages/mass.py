"""Compare faceted lamina moments to the analytic quarter cylinder."""

import argparse

import numpy as np
from area import cylinder
from creases import whole

from mesh_surf import (
    facet_mass_properties,
    surface_area,
    surface_centroid,
    surface_inertia,
)


def reference():
    mass = np.pi / 2
    center = np.array([1 / mass, 1 / mass, 0.5])
    xy = 0.5 - 1 / mass
    d = mass / 2 - 1 / mass
    q = np.array([[d, xy, 0], [xy, d, 0], [0, 0, mass / 12]])
    return mass, center, np.eye(3) * q.trace() - q


def audit():
    s = cylinder()
    view = whole(s)
    mass, center, tensor = reference()
    area = surface_area(s, area_tolerance=0.001, method="centered", subdivision="directional")
    centroid = surface_centroid(s, tolerance=0.001, max_depth=10)
    inertia = surface_inertia(s, tolerance=0.001, max_depth=10)
    assert area.converged and centroid.converged and inertia.converged
    assert inertia.error_interval(tensor)[0] == 0
    previous = np.full(3, np.inf)
    for chord in (1.0, 0.1, 0.01, 0.001):
        mesh = view.tessellate(chord_tolerance=chord)
        p = facet_mass_properties(mesh)
        errors = np.array(
            [
                abs(p.mass - mass),
                np.linalg.norm(p.centroid - center),
                np.linalg.norm(p.inertia - tensor),
            ]
        )
        for bound, error in zip(
            (
                area.error_interval(p.mass),
                centroid.error_interval(p.centroid),
                inertia.error_interval(p.inertia),
            ),
            errors,
            strict=True,
        ):
            assert bound[0] <= error <= bound[1]
        assert (errors < previous).all()
        previous = errors
        print(chord, len(mesh.triangles), *(format(x, ".7g") for x in errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
