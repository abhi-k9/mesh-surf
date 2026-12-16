"""Native chart covers for fixed-weight control moves."""

from bisect import bisect_left
from collections import defaultdict

from ._fan import CORNERS
from ._lr import Cell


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


def compact_level(surface, key, control):
    """Find the level of an added, non-LR control in an incident sector."""
    if control < surface._base.size or key in surface._regular:
        return None
    for detail in surface._in_cell.get(key, ()):
        if detail.lr is not None:
            continue
        # Nested handles are appended in increasing ID order.
        level = bisect_left(detail.handles, control)
        if level == len(detail.handles) or detail.handles[level] != control:
            continue
        window = detail.windows[key]
        if window.sharp_axis is None:
            return window, level, len(detail.handles)
    return None


def _band(window, start, stop):
    outer = 4.0 ** (-start)
    inner = 0.0 if stop is None else 4.0 ** (-stop)

    def span(axis, lo, hi):
        a, b = window.anchor[axis], window.scales[axis]
        return sorted((a + lo / b, a + hi / b))

    yield Cell(*span(0, inner, outer), *span(1, 0, outer))
    if inner:
        yield Cell(*span(0, 0, inner), *span(1, inner, outer))


def compact_cells(window, count, levels):
    """Union of closed supports, excluding cores replaced by deeper controls.

    A nonterminal basis is its profile minus the next one. Both are
    one on the inner sixteenth of its radius. Thus handles two levels
    apart have touching supports, and larger gaps leave a fixed band.
    """
    levels = sorted(levels)
    start = last = levels[0]
    for level in levels[1:]:
        if level > last + 2:
            yield from _band(window, start, last + 2)
            start = level
        last = level
    yield from _band(window, start, None if last + 1 == count else last + 2)
