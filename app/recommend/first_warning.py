"""First warning: when the forecast first warned about the moment on the cursor, and which actions the cards
listed at that time (the replay case on a recommendation card).

Reads the forecast replay (store.replay: time, tier, probability and alarm flag of every 5-minute sample; the
incident labels in the same table are never read) and, at the first warning, the cards the Recommendation Agent
produced for that moment. Returns a dict for the card builder; nothing in it is dated after the cursor.

A warning is an alarm sample (the forecast at its one-false-alarm-a-day threshold, as on the risk chart). It still
covers the cursor while the cursor is inside its horizon, so the first warning is the earliest alarm in the
horizon before the cursor. This is how reports/demo_cases.json measures the lead time of a warned incident.
"""
from __future__ import annotations

import copy
from functools import lru_cache

import polars as pl

from app import store

# Alarms closer together than this form one run, as on the risk chart (store._episodes merges at 30 minutes).
RUN_GAP_S = 1800
# How far back to look for the start of a run of alarms: one day is longer than any warning horizon.
RUN_LOOKBACK_S = 24 * 3600


def _alarms(system: str, horizon: int, lo: int, hi: int) -> pl.DataFrame:
    """Alarm samples of the forecast replay in [lo, hi], oldest first."""
    replay, _ = store.replay(system, horizon)
    in_range = (pl.col("e") >= lo) & (pl.col("e") <= hi)
    return replay.filter(in_range & pl.col("alarm")).select("e", "tier", "prob")


def _run_start(system: str, horizon: int, first_alarm: int) -> int:
    """Start of the run of alarms (gaps under RUN_GAP_S) that the first warning belongs to."""
    times = _alarms(system, horizon, first_alarm - RUN_LOOKBACK_S, first_alarm)["e"].to_list()
    start = first_alarm
    for earlier in reversed(times[:-1]):
        if start - earlier >= RUN_GAP_S:
            break
        start = earlier
    return start


@lru_cache(maxsize=32)
def _cards_listed_at(system: str, horizon: int, moment: int) -> tuple[dict, ...]:
    """Category, playbook entry and actions of each card the Recommendation Agent showed at `moment`."""
    from app.agents import recommendation
    from app.agents.base import Ctx
    result = recommendation.run(Ctx(system, moment, horizon), with_first_warning=False)
    listed = []
    for card in result["output"].get("cards", []):
        actions = [{"text": step["text"], "tier": step["tier"], "needs_approval": step["needs_approval"]}
                   for step in card["actions"]]
        listed.append({"category": card["category"], "title": card["title"], "playbook_id": card["playbook"]["id"],
                       "wording": card["wording"]["verb"], "actions": actions})
    return tuple(listed)


def first_warning(system: str, horizon: int, asof: int) -> dict:
    """The earliest alarm whose horizon still covers asof, the run of alarms it belongs to, and the cards listed
    when it was raised; {"available": False, ...} when no alarm covers asof."""
    covering = _alarms(system, horizon, asof - horizon * 60, asof)
    if covering.is_empty():
        return {"available": False, "horizon_min": horizon,
                "text": f"No forecast alarm in the {store._dur(horizon)} before this moment"}
    first, last = covering.row(0, named=True), covering.row(-1, named=True)
    first_at = int(first["e"])
    minutes_before = round((asof - first_at) / 60)
    run_start = _run_start(system, horizon, first_at)
    text = (f"First warning at {store._fmt(first_at)[11:]}, {minutes_before} min before this moment: "
            f"{first['tier']} forecast (p = {float(first['prob']):.2f}) of a new incident within {store._dur(horizon)}")
    if run_start < first_at:
        text += f"; alarms had been running since {store._fmt(run_start)[11:]}"
    return {"available": True, "at": first_at, "minutes_before": minutes_before, "horizon_min": horizon,
            "tier": first["tier"], "probability": round(float(first["prob"]), 4), "last_alarm": int(last["e"]),
            "alarms": covering.height, "run_start": run_start, "text": text,
            "listed_then": copy.deepcopy(list(_cards_listed_at(system, horizon, first_at)))}


def for_issue(warning: dict | None, category: str) -> dict:
    """The first warning as one card shows it: the system-wide warning plus what was listed then for this issue."""
    if not warning:
        return {"available": False, "text": "First warning not looked up"}
    if not warning["available"]:
        return dict(warning)
    then = next((item for item in warning["listed_then"] if item["category"] == category), None)
    if then:
        steps = "; ".join(step["text"] for step in then["actions"])
        issue_text = f"This issue was listed then (playbook {then['playbook_id']}): {steps}"
    else:
        others = ", ".join(item["title"] for item in warning["listed_then"]) or "nothing"
        issue_text = f"This issue was not listed then; the cards were: {others}"
    return dict(warning, this_issue_then=then, issue_text=issue_text)
