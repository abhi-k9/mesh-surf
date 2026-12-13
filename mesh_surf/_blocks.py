"""Independent dense blocks of a sparse row or column map."""

from collections import defaultdict

import numpy as np


def matrix_blocks(columns):
    """Yield column labels, row labels and one connected component at a time."""
    owners = defaultdict(list)
    for key, entries in columns.items():
        for row in entries:
            owners[row].append(key)

    visited = set()
    for root in columns:
        if root in visited:
            continue
        pending = [root]
        block, rows = [], {}
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            block.append(key)
            for row in columns[key]:
                if row not in rows:
                    rows[row] = len(rows)
                    pending.extend(owners[row])
        matrix = np.zeros((len(rows), len(block)))
        for j, key in enumerate(block):
            for row, factor in columns[key].items():
                matrix[rows[row], j] = factor
        yield block, list(rows), matrix
