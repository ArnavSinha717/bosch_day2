"""C3 correlated grouping on streams, with the merge edges kept so the UI can say *why* streams were grouped.

A stream is one (category, entity) run of error-like lines with no gap over 30 minutes (see `correlate.py`).
`merge` reads aligned arrays of stream start, end, category code and entity code, and returns a component (group)
id per stream plus every link that satisfied a merge rule, as an edge (earlier stream, later stream, rule):

    entity    the new stream starts while (or within 30 min after) another stream on the same entity is active
    category  the new stream has the same category as the latest-starting stream of that category, and starts
              within 5 minutes of it (one event hitting several entities at once)

Groups are formed exactly like `correlate._merge`, but on stream rows instead of log lines. Replay
(`app.store.window`) cuts the streams at the cursor before merging, so nothing seen after the cursor can influence a
group. `codes` turns category or entity names into the integer codes `merge` expects.
"""
from __future__ import annotations

import numpy as np

GAP = 1800      # same rule as correlate.py: 30 minutes of silence on an entity ends an incident there
ONSET_S = 300   # same rule as correlate.py: same-category streams starting within 5 minutes are one event


class _DisjointSets:
    """Union-find over stream indices, with path halving."""

    def __init__(self, size: int):
        self.parent = np.arange(size)

    def find(self, member: int) -> int:
        """Root of the set holding member (path halving keeps the trees shallow)."""
        parent = self.parent
        while parent[member] != member:
            parent[member] = parent[parent[member]]
            member = parent[member]
        return member

    def join(self, anchor: int, newcomer: int) -> None:
        """Merge newcomer's set into anchor's; anchor's root stays the root, which fixes the component numbering."""
        anchor_root, newcomer_root = self.find(anchor), self.find(newcomer)
        if anchor_root != newcomer_root:
            self.parent[newcomer_root] = anchor_root


def merge(start: np.ndarray, end: np.ndarray, cat: np.ndarray, ent: np.ndarray
          ) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """Component id per stream and the list of merge edges (a, b, rule). Inputs are aligned arrays."""
    sets = _DisjointSets(start.size)
    edges: list[tuple[int, int, str]] = []
    longest_on_entity: dict[int, int] = {}    # entity code -> the stream on it that ends last so far
    latest_of_category: dict[int, int] = {}   # category code -> the stream of it that started last so far
    for stream in np.argsort(start, kind="stable"):
        stream = int(stream)
        entity, category = int(ent[stream]), int(cat[stream])
        previous = longest_on_entity.get(entity)
        if previous is not None and end[previous] + GAP >= start[stream]:
            sets.join(previous, stream)
            edges.append((previous, stream, "entity"))
        if previous is None or end[stream] > end[previous]:
            longest_on_entity[entity] = stream
        peer = latest_of_category.get(category)
        if peer is not None and start[stream] - start[peer] <= ONSET_S:
            sets.join(peer, stream)
            edges.append((peer, stream, "category"))
        latest_of_category[category] = stream
    roots = np.array([sets.find(i) for i in range(start.size)], dtype=np.int64)
    _, comp = np.unique(roots, return_inverse=True)
    return comp, edges


def codes(values: list | np.ndarray) -> np.ndarray:
    """Stable integer codes for a list/array of strings."""
    as_text = np.asarray(values, dtype=object).astype(str)
    _, inverse = np.unique(as_text, return_inverse=True)
    return inverse.astype(np.int64)
