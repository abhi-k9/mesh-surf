"""Independent numerical checks for stretch control at a cubic pole."""

from nested import example

from mesh_surf import InfluenceField

LEVELS = (1, 2, 5, 8)
LIMITS = {
    "allow_poles": True,
    "split_profiles": True,
    "min_stretch": 0.95,
    "max_stretch": 1.05,
    "max_boxes": 48,
    "keep_regions": True,
}


def case(level):
    """Shrink displacement with the square of the support radius."""
    s, h = example(level)
    move = InfluenceField(s, [h]).plan_translation([0, 0, 1e-5 * 16.0 ** (1 - level)])
    report = move.check_motion(**LIMITS)
    assert report.clear and report.boxes_checked == 48 and len(report.regions) == 48
    assert 0.95 <= report.stretch_lower <= 1 <= report.stretch_upper <= 1.05
    return s, move, report


def sample_leaves(s, move, report):
    """Compare every leaf against physical stretches from the two native Jacobians."""
    import numpy as np

    rng = np.random.default_rng(1201)
    fractions = np.linspace(0.0, 1.0, 9)[:, None, None, None]
    count = 0
    for chart in sorted({r.chart for r in report.regions}):
        leaves = [r for r in report.regions if r.chart == chart]
        a, b, c, d = np.asarray([r.bounds for r in leaves]).T[:, :, None]
        u = a + (b - a) * rng.random((len(a), 32))
        v = c + (d - c) * rng.random(u.shape)
        base = s.derivatives(chart, u, v)
        delta = move.offset_derivatives(chart, u, v)
        J = np.stack((base.du, base.dv), axis=-1).reshape(-1, 3, 2)
        D = np.stack((delta.du, delta.dv), axis=-1).reshape(-1, 3, 2)
        # In an orthonormal reference basis, J=QR gives (J+tD)R⁻¹.
        R = np.linalg.qr(J, mode="r")
        stretches = np.linalg.svd((J + fractions * D) @ np.linalg.inv(R), compute_uv=False)
        values = stretches.reshape(len(fractions), len(leaves), -1, 2)
        for leaf, xy in zip(leaves, values.swapaxes(0, 1), strict=True):
            assert leaf.stretch_lower <= xy[..., 1].min() + 1e-10
            assert leaf.stretch_upper >= xy[..., 0].max() - 1e-10
            assert leaf.anisotropy_upper >= (xy[..., 0] / xy[..., 1]).max() - 1e-10
        count += stretches.size // 2
    return count
