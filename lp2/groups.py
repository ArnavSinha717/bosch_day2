"""C3 correlated grouping on streams, with the merge edges kept so the UI can say *why* streams were grouped.

A stream is one (category, entity) run of error-like lines with no gap over 30 minutes (see `correlate.py`).
Groups are formed exactly like `correlate._merge`, but on stream rows instead of log lines, and every link that
satisfied a merge rule is returned as an edge:

    entity    the new stream starts while (or within 30 min after) another stream on the same entity is active
    category  the new stream has the same category as the latest-starting stream of that category, and starts
              within 5 minutes of it (one event hitting several entities at once)

`as_of` replays the grouping with only what was observable before a cursor: streams that had not started are
dropped, the others are cut at the cursor (their end and line counts), and the merge is recomputed. Nothing seen
after the cursor can influence a group shown in replay.
"""
from __future__ import annotations

import numpy as np

GAP = 1800
ONSET_S = 300


def merge(start: np.ndarray, end: np.ndarray, cat: np.ndarray, ent: np.ndarray):
    """Component id per stream and the list of merge edges (a, b, rule). Inputs are aligned arrays."""
    n = start.size
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges: list[tuple[int, int, str]] = []
    last_ent: dict[int, int] = {}
    last_cat: dict[int, int] = {}
    for c in np.argsort(start, kind="stable"):
        c = int(c)
        a = last_ent.get(int(ent[c]))
        if a is not None and end[a] + GAP >= start[c]:
            ra, rc = find(a), find(c)
            if ra != rc:
                parent[rc] = ra
            edges.append((a, c, "entity"))
        if a is None or end[c] > end[a]:
            last_ent[int(ent[c])] = c
        b = last_cat.get(int(cat[c]))
        if b is not None and start[c] - start[b] <= ONSET_S:
            rb, rc = find(b), find(c)
            if rb != rc:
                parent[rc] = rb
            edges.append((b, c, "category"))
        last_cat[int(cat[c])] = c
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, comp = np.unique(roots, return_inverse=True)
    return comp, edges


def codes(values) -> np.ndarray:
    """Stable integer codes for a list/array of strings."""
    _, inv = np.unique(np.asarray(values, dtype=object).astype(str), return_inverse=True)
    return inv.astype(np.int64)
