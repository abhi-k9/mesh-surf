"""Edge incidence, orientation constraints and vertex links on indexed triangles."""

from dataclasses import dataclass

import numpy as np

from ._tessellate import _groups
from ._triangle_split import _key, _pairs


@dataclass(frozen=True)
class ShellIssue:
    """A defect with vertex IDs and triangle rows in the assembled arrays."""

    reason: str
    vertices: tuple[int, ...]
    faces: tuple[int, ...]


def _forest(size, left, right, parity=None):
    """Connect pairs by linking larger roots downward, then shortening paths.

    With parity, flip[i] records whether i must be reversed relative to its
    parent. XOR composes these relations as paths shorten. Check the original
    constraints afterwards since an inconsistent cycle has no solution.
    """
    root = np.arange(size)
    flip = None if parity is None else np.zeros(size, dtype=bool)
    while True:
        a, b = root[left], root[right]
        if np.array_equal(a, b):
            return root, flip
        hi, lo = np.maximum(a, b), np.minimum(a, b)
        np.minimum.at(root, hi, lo)
        if flip is not None:
            # Any chosen link to the same parent must give the same sign
            # in an orientable component. Keep a deterministic witness.
            match = np.flatnonzero((hi != lo) & (root[hi] == lo))
            pick = np.full(size, len(left), dtype=np.intp)
            np.minimum.at(pick, hi[match], match)
            i = pick[pick != len(left)]
            flip[hi[i]] = parity[i] ^ flip[left[i]] ^ flip[right[i]]
        while not np.array_equal(root, grand := root[root]):
            if flip is not None:
                flip ^= flip[root]
            root = grand


def _duplicates(triangles):
    keys = np.sort(triangles, axis=1)
    order = np.lexsort(keys.T)
    same = np.all(keys[order[1:]] == keys[order[:-1]], axis=1)
    starts = np.flatnonzero(same & ~np.r_[False, same[:-1]])
    ends = np.flatnonzero(same & ~np.r_[same[1:], False])
    for a, b in zip(starts, ends, strict=True):
        rows = tuple(map(int, order[a : b + 2]))
        yield ShellIssue("duplicate_face", tuple(map(int, keys[rows[0]])), rows)


def _fans(corners, left, right, same):
    """Connect corners only through edges incident on their common vertex."""
    # A slot names the triangle corner where its directed edge starts.
    ln = left + 1 - 3 * (left % 3 == 2)
    rn = right + 1 - 3 * (right % 3 == 2)
    starts = np.concatenate((left, ln))
    ends = np.concatenate((np.where(same, right, rn), np.where(same, rn, right)))
    root, _ = _forest(corners.size, starts, ends)
    count = np.bincount(corners[root == np.arange(corners.size)])
    # With at most two faces per edge, a connected link is a path or a
    # cycle. Distinct link components indicate a pinch even on a closed mesh.
    bad = np.flatnonzero(count[corners] > 1)
    if bad.size:
        for v, group in _groups(corners[bad]):
            yield ShellIssue("disconnected_fan", (int(v),), tuple(map(int, bad[group] // 3)))


def _edge_issue(reason, triangles, slots):
    i, j = divmod(int(slots[0]), 3)
    a, b = triangles[i, j], triangles[i, (j + 1) % 3]
    return ShellIssue(reason, (int(min(a, b)), int(max(a, b))), tuple(map(int, slots // 3)))


def topology(triangles):
    """Return component labels, reversal mask, edge counts, free slots and issues."""
    corners = triangles.ravel()
    keys = _key(corners, triangles[:, [1, 2, 0]].ravel(), int(corners.max()) + 1)
    order = np.argsort(keys, kind="stable")
    equal = keys[order[1:]] == keys[order[:-1]]
    starts = np.r_[0, np.flatnonzero(~equal) + 1]
    counts = np.diff(np.r_[starts, order.size])
    # Pair consecutive uses so all faces incident on a nonmanifold edge
    # belong to the same diagnostic component.
    left, right = order[:-1][equal], order[1:][equal]
    same = corners[left] == corners[right]
    roots, flip = _forest(len(triangles), left // 3, right // 3, same)
    _, labels = np.unique(roots, return_inverse=True)
    edge_counts = np.bincount(labels[order[starts] // 3])
    free = order[starts[counts == 1]]
    issues = list(_duplicates(triangles))
    for j in np.flatnonzero(counts > 2):
        slots = order[starts[j] : starts[j] + counts[j]]
        issues.append(_edge_issue("nonmanifold_edge", triangles, slots))
    issues.extend(_fans(corners, left, right, same))
    blocked = np.zeros(len(edge_counts), dtype=bool)
    for issue in issues:
        blocked[labels[list(issue.faces)]] = True
    conflict = (flip[left // 3] ^ flip[right // 3]) != same
    for j in np.flatnonzero(conflict & ~blocked[labels[left // 3]]):
        issues.append(_edge_issue("orientation_conflict", triangles, np.array([left[j], right[j]])))
    blocked[labels[left[conflict] // 3]] = True
    # A spanning forest's arbitrary choice on a defective component is
    # not a repair. Preserve the original order there.
    flip[blocked[labels]] = False
    return labels, flip, edge_counts, free, issues


def boundaries(triangles, free, labels, flip):
    """Group the free edges of the input by component, applying solved flips."""
    if not free.size:
        return {}
    edges = _pairs(triangles, free)
    reverse = flip[free // 3]
    edges[reverse] = edges[reverse, ::-1]
    return {i: edges[rows] for i, rows in _groups(labels[free // 3])}


def loops(edges):
    """Walk the successor permutation of a manifold's oriented free edges."""
    successor = dict(edges.tolist())
    for start in sorted(successor):
        if start in successor:
            path = [start]
            while path[-1] != start or len(path) == 1:
                path.append(successor.pop(path[-1]))
            yield tuple(path)
