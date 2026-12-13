"""Compare model-space chord and angular criteria."""

import argparse

import numpy as np
from creases import whole
from intersections import plane
from isolation import circle, graph
from sync import pair

from mesh_surf import SplinePanel, assemble_shell, classify_solid, synchronize_trims


def bowl():
    h = (0.25, -0.25, 0.25)
    return whole(
        SplinePanel(
            [[[u / 2, v / 2, x + y] for v, y in enumerate(h)] for u, x in enumerate(h)], degree=2
        )
    )


def audit():
    v = bowl()
    for tolerance in (0.2, 0.05, 0.01, 0.002):
        m = v.tessellate(chord_tolerance=tolerance, normals=True)
        assert not m.truncated and m.max_error <= tolerance
        x, y = m.uv.transpose(2, 0, 1)
        normal = np.stack((1 - 2 * x, 1 - 2 * y, np.ones_like(x)), axis=-1)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        a, b, c = m.vertices[m.triangles].transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        face /= np.linalg.norm(face, axis=1, keepdims=True)
        angle = np.arccos(np.clip(np.sum(face[:, None] * normal, axis=2), -1, 1))
        np.testing.assert_allclose(m.corner_angles, angle, atol=1e-12, rtol=0)
        print(
            f"chord {tolerance:.3g}  {len(m.triangles)} triangles  worst corner {np.degrees(m.max_corner_angle):.4f} degrees"
        )

    for degrees in (15, 8, 5, 2):
        m = v.tessellate(chord_tolerance=0.2, normal_tolerance=np.deg2rad(degrees))
        assert not m.truncated and m.max_normal_error <= np.deg2rad(degrees)
        assert m.max_corner_angle <= m.max_normal_error
        print(
            f"target {degrees} degrees  {len(m.triangles)} triangles  measured {np.degrees(m.max_normal_error):.4f} degrees"
        )

    center = (0.33, 0.67)
    views, _ = pair(graph(circle(*center, 0.2)), plane(0), (center, center))
    for angle in (0.1, 0.05):
        r = synchronize_trims(
            *views,
            normal_tolerance=angle,
            gap_tolerance=0.01,
            chord_tolerance=0.05,
            max_depth=6,
            max_triangles=1000,
            bounded=True,
        )
        assert not r.issues, r.issues
        assert classify_solid(assemble_shell(r)).valid
        assert max(r.first.max_normal_error, r.second.max_normal_error) <= angle
        print(
            f"rim target {angle}  bowl {len(r.first.triangles)}  lid {len(r.second.triangles)}  measured {r.first.max_normal_error:.6g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
