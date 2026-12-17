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
