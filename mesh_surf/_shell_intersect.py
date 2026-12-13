"""Interference queries on triangulated shell snapshots."""

from dataclasses import dataclass

import numpy as np

from ._shell import ShellReport
from ._spatial import count
from ._triangle_contact import contact
from ._triangle_filter import remaining
from ._triangle_tree import TriangleTree, candidates

_DEFAULT_MAX_PAIRS = 2_000_000


@dataclass(frozen=True)
class ShellContact:
    """One triangle pair and its intersection in model space.

    The faces index the input triangle tables. Components index the corresponding
    component tuples. A touch is a point or segment, a crossing is an interior
    segment and an overlap is a coplanar convex polygon, without a repeated end.
    """

    faces: tuple[int, int]
    components: tuple[int, int]
    kind: str
    points: tuple[tuple[float, float, float], ...]
    shared_vertices: tuple[int, ...]


@dataclass(frozen=True)
class ShellIntersectionReport:
    """Contacts, unresolved degenerate face pairs and search counters."""

    contacts: tuple[ShellContact, ...]
    unresolved: tuple[tuple[int, int], ...]
    pairs_checked: int
    exact_pairs: int
    truncated: bool

    @property
    def clear(self):
        """The complete query found no unexpected triangle contacts."""
        return not (self.contacts or self.unresolved or self.truncated)


def _index(shell):
    labels = np.empty(len(shell.triangles), dtype=np.intp)
    bad = np.zeros(len(labels), dtype=bool)
    for i, component in enumerate(shell.components):
        labels[component.faces] = i
    for issue in shell.issues:
        if issue.reason == "degenerate_face":
            bad[list(issue.faces)] = True
    return labels, bad


def _contact(first, second, i, j, labels, other):
    a, b = first.triangles[i].tolist(), second.triangles[j].tolist()
    shared = [k for k, v in enumerate(a) if v in b] if first is second else []
    hit = contact(first.vertices[a], second.vertices[b], shared)
    if hit is None:
        return None
    kind, points = hit
    return ShellContact(
        (i, j), (int(labels[i]), int(other[j])), kind, points, tuple(sorted(a[k] for k in shared))
    )


def shell_intersections(first, second=None, *, max_pairs=_DEFAULT_MAX_PAIRS):
    """Find unintended intersections within one shell or between two shells.

    Use the ShellReport returned by assemble_shell or check_shell. In a self
    query (second omitted or identical to first), allow precisely the vertex
    or edge shared by index. Distinct reports use independent vertex IDs.

    max_pairs limits triangle pairs whose closed bounding boxes overlap.
    Pairs involving a numerically degenerate triangle remain unresolved.
    This tests the stored triangles, without a clearance band, containment
    classification or inference about the underlying continuous surfaces.
    """
    if second is None:
        second = first
    if not isinstance(first, ShellReport) or not isinstance(second, ShellReport):
        raise TypeError("expected ShellReport inputs")
    limit = count(max_pairs, "max_pairs")
    report, _, _ = _search(first, second, limit)
    return report


def _search(first, second, limit):
    """Keep the first hierarchy and face labels available for containment rays."""
    tree = TriangleTree(first)
    labels, bad = _index(first)
    if first is second:
        other_tree, other, invalid = tree, labels, bad
    else:
        other_tree = TriangleTree(second)
        other, invalid = _index(second)

    contacts, unresolved = [], []
    checked = exact = 0
    truncated = False
    for x, y in candidates(tree, other_tree):
        available = limit - checked
        if len(x) > available:
            x, y = x[:available], y[:available]
            truncated = True
        checked += len(x)
        skip = bad[x] | invalid[y]
        if skip.any():
            unresolved.extend(zip(x[skip].tolist(), y[skip].tolist(), strict=True))
            x, y = x[~skip], y[~skip]
        rows = remaining(first, second, x, y)
        exact += len(rows)
        for i, j in zip(x[rows].tolist(), y[rows].tolist(), strict=True):
            hit = _contact(first, second, i, j, labels, other)
            if hit is not None:
                contacts.append(hit)
        if truncated:
            break
    contacts.sort(key=lambda c: c.faces)
    report = ShellIntersectionReport(
        tuple(contacts), tuple(sorted(unresolved)), checked, exact, truncated
    )
    return report, tree, labels
