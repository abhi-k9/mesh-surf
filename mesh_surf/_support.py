"""Native chart covers for fixed-weight control moves."""

from collections import defaultdict

from ._fan import CORNERS


def sector(chart, cell):
    return chart, CORNERS.index((int(cell.u0 >= 0.5), int(cell.v0 >= 0.5)))


def overlaps(a, b):
    """A shared boundary alone has no changing interior on the other side."""
    return a.u0 < b.u1 and b.u0 < a.u1 and a.v0 < b.v1 and b.v0 < a.v1


class WindowIndex:
    """Classify native roots against an edit, including partial overlaps."""

    def __init__(self, surface, windows):
        self.exact = set()
        self.partial = defaultdict(list)
        for chart, box in windows:
            if chart is None:
                self.exact.add((chart, box))
                continue
            lr = surface._chart_basis(chart)
            # Inside the LR square the native roots coincide with LR cells.
            if (
                lr is not None
                and 0.25 <= box.u0
                and box.u1 <= 0.75
                and 0.25 <= box.v0
                and box.v1 <= 0.75
                and box in lr.layout.cell_ids
            ):
                self.exact.add((chart, box))
            else:
                self.partial[sector(chart, box)].append(box)

    def touches(self, chart, cell):
        if (chart, cell) in self.exact:
            return True
        return chart is not None and any(
            overlaps(cell, b) for b in self.partial.get(sector(chart, cell), ())
        )


def compact_box(surface, key, control):
    """Outer support of a smooth control in unwarped chart coordinates."""
    from ._lr import Cell

    if control < surface._base.size or key in surface._regular:
        return None
    for detail in surface._in_cell.get(key, ()):
        if detail.lr is not None or control not in detail.handles:
            continue
        window = detail.windows[key]
        if window.sharp_axis is not None:
            return None
        level = detail.handles.index(control)
        bounds = []
        for anchor, scale in zip(window.anchor, window.scales, strict=True):
            bounds.extend(sorted((anchor, anchor + 4.0 ** (-level) / scale)))
        return window.anchor, level, Cell(*bounds)
    return None
