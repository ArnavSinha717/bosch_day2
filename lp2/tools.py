"""Read-only tools for tomorrow's agents (Correlation, Prediction, Recommendation, Advisor).

Every tool returns plain JSON-able dicts built from measured artefacts; none calls an LLM. An agent may only
state numbers that appear in a tool result (same rule as the Day 1 verifier).

    get_risk(system, at, horizon)        calibrated risk, tier, drivers (Shapley), evidence lines, actions
    list_incidents(system, n)            largest correlated incidents with timelines
    get_incident(system, index)          one incident timeline
    root_cause(app)                      Hadoop root-cause predictions and truth for one application
    benchmark(system)                    headline prediction numbers (rolling origin) per horizon
    transfer()                           BGL -> Thunderbird results (Z0 / Z1 / F-k)
    explain_metric(name)                 what a metric means, in one paragraph
"""
from __future__ import annotations

import json

from . import common as C


def _load(name: str):
    p = C.REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def get_risk(system: str, at: int, horizon: int = 120) -> dict:
    from .serve import risk
    return risk(system, at, horizon)


def list_incidents(system: str, n: int = 10) -> list[dict]:
    t = _load(f"incidents_{system}.json") or []
    return [{"index": i, "start": x["start"], "duration_min": round(x["duration_min"], 1), "lines": x["lines"],
             "entities": x["entities"], "categories": x["categories"], "alert_label": x["alert_label"]}
            for i, x in enumerate(t[:n])]


def get_incident(system: str, index: int) -> dict:
    t = _load(f"incidents_{system}.json") or []
    return t[index] if 0 <= index < len(t) else {"error": "no such incident"}


def root_cause(app: str) -> dict:
    r = _load("rootcause_hadoop.json") or {}
    for row in r.get("per_app", []):
        if row["app"] == app:
            pred = row.get("R2_zero_shot_semantic")
            return {**row, "recommended_action": r["playbook"].get(pred, {}),
                    "method_accuracy": {k: v["accuracy"] for k, v in r["methods"].items()}}
    return {"error": "unknown application"}


def benchmark(system: str) -> dict:
    r = _load(f"pred_rolling_{system}.json")
    if not r:
        return {"error": "not evaluated yet"}
    out = {"test_incidents": r["pooled"]["test_onsets"], "test_days": r["pooled"]["test_days"], "horizons": {}}
    for H, rows in r["horizons"].items():
        best = max(rows.items(), key=lambda kv: kv[1]["ranking"]["ap"] or 0)
        out["horizons"][H] = {"base_rate": best[1]["ranking"]["base_rate"], "best_model": best[0],
                              "best_ap": best[1]["ranking"]["ap"],
                              "recall_at_1_fa_per_day": best[1]["at_budget"]["1.0"]["recall"],
                              "median_lead_min": best[1]["at_budget"]["1.0"]["median_lead_min"]}
    return out


def transfer() -> dict:
    return _load("pred_cross_bgl_to_thunderbird.json") or {"error": "not evaluated yet"}


METRICS = {
    "ap": "Average precision: area under the precision-recall curve over all samples. Equal to the base rate "
          "(share of positive samples) means no skill; 1.0 is perfect.",
    "recall_at_budget": "Share of incidents that got an alarm in the H minutes before they started, with the "
                        "threshold set on earlier data so that false alarms stay within the budget per day.",
    "lead_time": "Minutes between the first alarm and the incident start.",
    "false_alarms_per_day": "Alarm episodes (alarms < 30 min apart merged) with no incident within H minutes.",
    "purity": "Within one correlated incident, the share of alert lines carrying its most common alert label.",
    "fragmentation": "How many correlated incidents one real incident was split into (1 is ideal).",
}


def explain_metric(name: str) -> str:
    return METRICS.get(name, "unknown metric")
