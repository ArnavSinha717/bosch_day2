"""The Advisor's tools: thin read-only functions over the case file, the store and the retrieval store.

Each tool returns plain data; the matching `*_item` function turns its result into an evidence item an answer can
cite (`CMP`, `SIM`, `LOG`, or a passage ID). The graph records every call in the trace through `app.agents.base.Run`,
like the other agents' tools. No tool reads anything after the replay time, and none returns raw log text.
"""
from __future__ import annotations

import json
import statistics
from functools import lru_cache

import numpy as np

from app import skeptic, store
from app.advisor import index
from app.advisor.casefile import case_file
from app.advisor.evidence import clock, count, day, duration, make_item, plural, when

BIN = store.BIN
SIMILAR_SHOWN = 3          # the latest few earlier incidents are enough to answer "has this happened before"
LOG_LINES_SHOWN = 5        # line references returned by search_logs


def get_case(system: str, asof: int, horizon: int = 120, start: int | None = None) -> dict:
    """The case file for this replay moment."""
    return case_file(system, asof, horizon, start)


# ------------------------------------------------------------------ compare_to_normal
def compare_to_normal(system: str, time: int, asof: int) -> dict:
    """How the 5-minute bin at `time` compares with the same hour of day in the training period.

    Reuses the Skeptic's daily-rhythm calculation (its tables cut at the replay time, its percentile)."""
    tables = skeptic.tables(system).until(asof // BIN)
    rhythm = skeptic.rhythm_thresholds(tables)
    bin_index = min(int(time), int(asof) - BIN) // BIN      # the last whole bin before the replay time at most
    position = int(np.searchsorted(tables.act_bin, bin_index, "left"))
    logged = position < tables.act_bin.size and int(tables.act_bin[position]) == bin_index
    lines, error_lines = 0, 0                                # a bin with no row logged nothing
    if logged:
        lines, error_lines = int(tables.act_total[position]), int(tables.act_err[position])
    hour_of_day = int(bin_index * BIN // 3600 % 24)
    usual = rhythm.get(hour_of_day)
    out = {"time": bin_index * BIN, "lines": lines, "error_lines": error_lines,
           "percentile": skeptic.CONFIG["rhythm_percentile"], "available": usual is not None}
    if usual is None:
        return out
    above_lines = usual["lines"] > 0 and lines >= usual["lines"]
    above_error_lines = usual["err"] > 0 and error_lines >= usual["err"]
    return {**out, "usual_lines": usual["lines"], "usual_error_lines": usual["err"], "scope": usual["scope"],
            "above_lines": above_lines, "above_error_lines": above_error_lines}


def comparison_item(result: dict, asof: int) -> dict:
    """compare_to_normal as a citable item (`CMP`)."""
    at = when(result["time"], asof)
    if not result["available"]:
        text = f"No training-period bins before the replay time to compare the {at} UTC bin with."
        return make_item("CMP", "comparison", "Compared with normal", text, facts=result, time=result["time"])
    above = result["above_lines"] or result["above_error_lines"]
    verdict = "above" if above else "within"
    text = (f"The 5-minute bin at {at} UTC had {count(result['lines'])} lines and {count(result['error_lines'])} "
            f"error-like lines; the {result['percentile']}th percentiles for {result['scope']} are "
            f"{count(result['usual_lines'])} and {count(result['usual_error_lines'])}, so it is {verdict} the usual "
            f"daily rhythm.")
    return make_item("CMP", "comparison", "Compared with normal", text, facts=result, time=result["time"],
                     link={"page": "overview"})


# ------------------------------------------------------------------ similar_incidents
@lru_cache(maxsize=2)
def _history(system: str) -> tuple[dict, ...]:
    """The system's correlated incident history (reports/incidents_<system>.json), read once."""
    path = store.C.REPORTS / f"incidents_{system}.json"
    return tuple(json.loads(path.read_text(encoding="utf-8")))


def _main_category(incident: dict) -> str:
    """The incident's event type with the most lines."""
    return max(incident["steps"], key=lambda step: step["lines"])["category"]


def similar_incidents(system: str, category: str, before: int) -> dict:
    """Earlier incidents whose main event type is `category` and that ended before `before`, with durations.

    `before` is the start of the incident being asked about (never later than the replay time), so the incident
    itself is not counted as an earlier one."""
    earlier = [incident for incident in _history(system)
               if _main_category(incident) == category and int(incident["end"]) < int(before)]
    earlier.sort(key=lambda incident: incident["start"])
    durations = [incident["duration_min"] for incident in earlier]
    latest_first = list(reversed(earlier[-SIMILAR_SHOWN:]))
    latest = [{"passage": f"H:{incident['incident']}", "start": int(incident["start"]), "end": int(incident["end"]),
               "duration_min": incident["duration_min"], "lines": incident["lines"], "entities": incident["entities"]}
              for incident in latest_first]
    median = statistics.median(durations) if durations else None
    return {"category": category, "count": len(earlier), "latest": latest, "median_duration_min": median}


def similar_item(result: dict, before: int) -> dict:
    """similar_incidents as a citable item (`SIM`)."""
    name = store.SHORT_CAT.get(result["category"], result["category"]).lower()
    if not result["count"]:
        text = f"No {name} incident ended before {clock(before)} UTC on {day(before)} in the BGL history."
        return make_item("SIM", "history", "Similar incidents", text, facts=result, time=before)
    latest = result["latest"][0]
    text = (f"{plural(result['count'], name + ' incident')} ended before {clock(before)} UTC on {day(before)}; "
            f"their median duration was {duration(result['median_duration_min'])}, and the latest began on "
            f"{day(latest['start'])} at {clock(latest['start'])} UTC.")
    return make_item("SIM", "history", "Similar incidents", text, facts=result, time=latest["end"])


# ------------------------------------------------------------------ search_logs
def search_logs(system: str, entity: str | None, category: str | None, lo: int, hi: int, asof: int) -> dict:
    """Error-like log runs in [lo, hi) before `asof`, for one entity (or a node's midplane) and event type.

    Returns line counts and line references only, never raw text."""
    window = store.window(system, int(lo), int(hi), int(asof))
    streams = store.streams(system)
    ids = window["ids"]
    keep = np.ones(ids.size, bool)
    if entity:
        stream_entity = entity
        if system == "bgl":      # BGL streams are per midplane: R27-M0-N4-I:J18-U11 is logged under R27-M0
            stream_entity = "-".join(entity.split("-")[:2])
        keep &= streams.entity[ids].astype(str) == stream_entity
    if category:
        keep &= streams.category[ids] == category
    order = np.argsort(window["start"][keep], kind="stable")
    first_lines = [int(x) for x in streams.first_line[ids[keep]][order][:LOG_LINES_SHOWN]]
    return {"entity": entity, "category": category, "window": [int(lo), int(hi)],
            "lines": int(window["lines"][keep].sum()), "runs": int(keep.sum()), "first_lines": first_lines}


def log_item(result: dict, asof: int) -> dict:
    """search_logs as a citable item (`LOG`)."""
    name = store.SHORT_CAT.get(result["category"], result["category"] or "error-like").lower()
    where = f"on {result['entity']}" if result["entity"] else "anywhere"
    lo, hi = result["window"]
    refs = ", ".join(f"L:{n}" for n in result["first_lines"])
    ending = f"; first lines {refs}." if refs else "."
    text = (f"Between {when(lo, asof)} and {when(min(hi, asof), asof)} UTC, {plural(result['lines'], name + ' line')} "
            f"were logged {where} in {plural(result['runs'], 'run')}{ending}")
    link = {"line": result["first_lines"][0]} if result["first_lines"] else {}
    return make_item("LOG", "log_search", "Log search", text, facts=result, time=min(hi, asof), link=link)


# ------------------------------------------------------------------ retrieve
def retrieve(query: str, collections: list[str], asof: int) -> list[dict]:
    """Passages from the retrieval store; a past incident only if it ended before `asof`."""
    return index.retrieve(query, collections, asof)


def passage_item(row: dict) -> dict:
    """A retrieved passage as a citable item (its own ID)."""
    return make_item(row["id"], "passage", row["title"], row["text"],
                     facts={"collection": row["collection"], "source": row["source"], "measured": row["measured"]},
                     time=row.get("end"), link={"passage": row["id"]})
