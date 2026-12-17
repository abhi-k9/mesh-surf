"""Native chart covers for fixed-weight control moves."""

from bisect import bisect_left
from collections import defaultdict
from typing import NamedTuple

from ._fan import CORNERS
from ._lr import Cell


class MoveWindow(NamedTuple):
    """One closed native rectangle in a conservative cover of a control edit."""

    chart: int | None
    bounds: Cell


def sector_box(k):
    return Cell(*(z for v in CORNERS[k] for z in (0.5 * v, 0.5 * v + 0.5)))


def sector(chart, cell):
    return chart, CORNERS.index((int(cell.u0 >= 0.5), int(cell.v0 >= 0.5)))


def overlaps(a, b):
    """A shared boundary alone has no changing interior on the other side."""
    return a.u0 < b.u1 and b.u0 < a.u1 and a.v0 < b.v1 and b.v0 < a.v1


class WindowIndex:
    """Classify native roots against an edit, including partial overlaps."""

    def __init__(self, surface, windows):
        self.sectors = set()
        self.exact = set()
        self.partial = defaultdict(list)
        for chart, box in windows:
            if chart is None:
                self.exact.add((chart, box))
                continue
            key = sector(chart, box)
            self.sectors.add(key)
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
                self.partial[key].append(box)

    def whole_sectors(self):
        """Expand to include fixed siblings of newly activated profiles."""
        expanded = WindowIndex(None, ())
        for key in self.sectors:
            expanded.sectors.add(key)
            expanded.partial[key].append(sector_box(key[1]))
        return expanded

    def touches(self, chart, cell):
        if (chart, cell) in self.exact:
            return True
        return chart is not None and any(
            overlaps(cell, b) for b in self.partial.get(sector(chart, cell), ())
        )


def compact_level(surface, key, control):
    """Find the level of an added, non-LR control in an incident sector."""
    if control < surface._base.size:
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


def _band(window, start, stop, corner, cosine):
    """Bound a profile in chart coordinates before the smooth corner shear.

    For half-cell coordinates s,t, the correction to s has magnitude
    at most t (1-2t)_+^3 <= 27/512. In window units this is < 1/8.
    The mapped distance to either end lies between half and twice the
    original. At zero use st/(s+t) <= s, both tapers <= 1 and c >= -1/2.
    At one both tapers are <= 4(1-s), so use 4 * 27/512 < 1/2.
    """

    def limits(axis):
        a, b = window.anchor[axis], window.scales[axis]
        outer = 4.0 ** (-start)
        inner = 0.0 if stop is None else 4.0 ** (-stop)
        if cosine is not None:
            # Only expand the side on which the shear can enlarge support.
            if (a == corner[axis]) == (cosine < 0):
                outer = min(2 * outer, outer + 0.125)
            else:
                inner *= 0.5
        return a, a + inner / b, a + outer / b

    u, mid_u, end_u = limits(0)
    v, mid_v, end_v = limits(1)
    yield Cell(*sorted((mid_u, end_u)), *sorted((v, end_v)))
    if stop is not None:
        yield Cell(*sorted((u, mid_u)), *sorted((mid_v, end_v)))


def compact_cells(window, count, levels, corner, cosine):
    """Union of closed supports, excluding cores replaced by deeper controls.

    A nonterminal basis is its profile minus the next one. Both are
    one on the inner sixteenth of its radius. Thus handles two levels
    apart have touching supports, and larger gaps leave a fixed band.
    """
    levels = sorted(levels)
    start = last = levels[0]
    for level in levels[1:]:
        if level > last + 2:
            yield from _band(window, start, last + 2, corner, cosine)
            start = level
        last = level
    yield from _band(window, start, None if last + 1 == count else last + 2, corner, cosine)


def _subtract(box, cut):
    if not overlaps(box, cut):
        yield box
        return
    a, b, c, d = box
    lo, hi = max(a, cut.u0), min(b, cut.u1)
    if a < lo:
        yield Cell(a, lo, c, d)
    if hi < b:
        yield Cell(hi, b, c, d)
    if c < cut.v0:
        yield Cell(lo, hi, c, cut.v0)
    if cut.v1 < d:
        yield Cell(lo, hi, cut.v1, d)


def uncovered(box, previous):
    """Clip against the few earlier smooth profiles in a mapped sector."""
    pieces = [box]
    for cut in previous:
        pieces = [part for p in pieces for part in _subtract(p, cut)]
        if not pieces:
            break
    return pieces


def panel_ids(surface, controls):
    return sorted({i for key in controls for i in surface._layout.incident(key)})


def panel_windows(surface, controls):
    return tuple(MoveWindow(None, surface.cells[i]) for i in panel_ids(surface, controls))


def mesh_windows(surface, controls):
    """Conservative support for active control IDs, without evaluating geometry."""
    sectors = set()
    local = {}
    compact = {}
    for i in controls:
        for f, k in surface._incident[i]:
            lr = surface._chart_basis(f)
            if lr is None or i not in lr._by_id:
                entry = compact_level(surface, (f, k), i)
                if entry is None:
                    sectors.add((f, k))
                else:
                    window, level, count = entry
                    compact.setdefault((f, k, window.anchor), (window, count, []))[2].append(level)
            else:
                local.setdefault(f, set()).add(i)
    cover = []
    for f, k in sorted(sectors):
        box = sector_box(k)
        cover.append(MoveWindow(f, box))
    mapped = {}
    for (f, k, _), (window, count, levels) in sorted(compact.items()):
        if (f, k) not in sectors:
            cells = compact_cells(window, count, levels, CORNERS[k], surface._regular.get((f, k)))
            if (f, k) in surface._regular:
                previous = mapped.setdefault((f, k), [])
                cells = [part for box in cells for part in uncovered(box, previous)]
                previous.extend(cells)
            cover.extend(MoveWindow(f, box) for box in cells)
    for f, handles in sorted(local.items()):
        lr = surface._chart_basis(f)
        indices = {j for i in handles for j in lr.layout.incident(lr._by_id[i])}
        for j in sorted(indices):
            cell = lr.layout.mesh.cells[j]
            key = sector(f, cell)
            if key not in sectors:
                # Native LR cells have disjoint interiors. Clip only
                # against smooth covers enlarged by the corner shear.
                cover.extend(MoveWindow(f, b) for b in uncovered(cell, mapped.get(key, ())))
    return tuple(cover)
