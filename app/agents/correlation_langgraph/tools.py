"""Correlation Agent tools. Read-only; every span is clipped to the replay time (asof) and to 100 h of look-back."""
from __future__ import annotations

import numpy as np
import polars as pl

from app import store

MAX_LOOKBACK_H = 100
EDGE_S = 15 * 60          # an incident starting within 15 min of the window start may have begun earlier


def _clip(system: str, start: int, end: int, asof: int) -> tuple[int, int]:
    lo = max(int(start), asof - MAX_LOOKBACK_H * 3600, store.data_range(system)[0])
    return lo // store.BIN * store.BIN, min(int(end), asof)


def get_historical_data(system: str, start: int, end: int, asof: int) -> dict:
    """How much went wrong in [start, end): error lines, nodes with errors, groups of related errors."""
    lo, hi = _clip(system, start, end, asof)
    act = store.activity_df(system).filter((pl.col("bin") >= lo // store.BIN) & (pl.col("bin") < hi // store.BIN))
    L = store.group_list(system, lo, hi, asof, limit=1)
    return {"start": lo, "end": hi, "hours": round((hi - lo) / 3600, 1), "error_lines": int((act["err"] + act["fatal"]).sum()),
            "nodes": L["entities"], "groups": L["total_groups"]}


def build_evidence_graph(system: str, start: int, end: int, asof: int, top: int = 3) -> dict:
    """Group the errors of [start, end) into incidents (C3: same node within 30 min, or same error within 5 min) and,
    for each incident, record which error came first, what followed it on the same node and how far it spread."""
    lo, hi = _clip(system, start, end, asof)
    W = store.window(system, lo, hi, asof)
    big = [g for g in W["groups"] if g["max_severity"] >= 2 and not g["long_running"] and (g["lines"] >= 50 or g["entities"] >= 5)]
    incidents = []
    for g in sorted(big, key=lambda g: (not g["ongoing"], -g["entities"]))[:top]:
        R = store.incident_report(system, lo, hi, asof, g["key"])
        E = store.evidence_graph(system, lo, hi, asof, g["key"])
        cx = R.pop("context")
        keep = ("category", "name", "first_seen", "first_entity", "first_line", "lines", "entities", "precedes",
                "preceded_by", "spread_links", "cross_node")
        incidents.append({**R, "name": store.SHORT_CAT.get(g["dominant_category"], g["dominant_category"]),
                          "categories": sorted(g["category_lines"], key=lambda c: -g["category_lines"][c]),
                          "dependencies": [d["name"] for d in cx["dependencies"][:4]], "locations": cx["locations"][:4],
                          "starts_at_edge": R["start"] - lo < EDGE_S,
                          "evidence": [{k: c[k] for k in keep} for c in E["categories"]], "precedence": E["precedence"][:10]})
    return {"start": lo, "end": hi, "groups": len(W["groups"]), "incidents": incidents}


def transformer_inference(system: str, start: int, end: int, asof: int, horizon: int = 120) -> dict:
    """The N2 transformer's anomaly scores over [start, end): alarm runs and the highest score.
    Recorded out-of-sample inference from the rolling evaluation; scores, not probabilities."""
    lo, hi = _clip(system, start, end, asof)
    H = horizon if store._transformer_file(system, horizon) else 120
    if not store._transformer_file(system, H):
        return {"start": lo, "end": hi, "samples": 0, "alarm_runs": [], "note": "no transformer scores for this system"}
    e, _, score = store._transformer(system, H)
    a, z = np.searchsorted(e, lo), np.searchsorted(e, hi)
    runs = store.anomalies(system, "transformer", lo, hi, asof, H)["regions"]
    k = a + int(np.argmax(score[a:z])) if z > a else None
    return {"start": lo, "end": hi, "samples": int(z - a), "max_score": None if k is None else round(float(score[k]), 4),
            "max_at": None if k is None else int(e[k]),
            "alarm_runs": [{"start": r["start"], "end": r["end"], "peak_score": r["peak_score"]} for r in runs],
            "note": "alarm = score above its fold's 1-false-alarm/day threshold; scores, not probabilities"}
