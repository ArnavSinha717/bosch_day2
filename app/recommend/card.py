"""Fixed-format recommendation card: one per issue, always with the same fields.

Reads the Recommendation Agent's rows (store.actions), the Prediction and Correlation Agents' outputs when the
pipeline ran them, the store's log lines and evidence, and the matched playbook entry (match.py). Returns one
card per issue, sorted by priority. All wording comes from templates in this file; every number on a card comes
from the agents' outputs or the store, never typed in.

| Field              | Source                                                                                  |
|--------------------|-----------------------------------------------------------------------------------------|
| predicted_incident | Prediction Agent output: forecast time and horizon (the window is "within H of t")      |
| risk               | Prediction Agent output: tier and calibrated probability                               |
| evidence           | log lines with line references (store.evidence) and the top Shapley drivers             |
| root_cause         | Correlation Agent's root-cause candidate, or "none identified"                          |
| actions            | the matched playbook entry only (match.py), each with tier and approval tag             |
| impact             | store.impact_of (through the Recommendation Agent's row)                                |
| time_to_failure    | Prediction Agent's time-to-incident view, labelled as an estimate                       |
| expected_recovery  | measured store.typical_duration; else the playbook's recovery_estimate, labelled        |
| confidence         | the measured confidence the agent already carries                                       |
| wording            | "act" for an issue observed now, or for a forecast whose tier came true at least       |
|                    | ACT_HIT_RATE of the time; otherwise "monitor and verify"                                |
| priority           | risk x impact / effort on the scales of PRIORITY_SCALES                                 |

A card also carries `first_warning` (first_warning.py): when the forecast first warned and what was listed then.
Times on a card are never after the replay time: the predicted window is stored as the forecast time plus the
horizon length, not as a future timestamp.
"""
from __future__ import annotations

import numpy as np

from app import store
from app.recommend import first_warning
from app.recommend import match as matcher

# The three number scales of the priority (risk x impact / effort). "Observed" = errors happening now with no
# forecast link (the Recommendation Agent's own priority label), ranked like a Medium forecast.
PRIORITY_SCALES = {
    "risk": {"High": 3, "Medium": 2, "Observed": 2, "Low": 1},
    "impact": {"High": 3, "Medium": 2, "Low": 1, "Not yet observed": 1},
    "effort": {"low": 1, "medium": 2, "high": 3},
}
FIELDS = ("predicted_incident", "risk", "evidence", "root_cause", "actions", "impact", "time_to_failure",
          "expected_recovery", "confidence", "wording", "priority")

# A forecast-only card says "act" only when at least half of the past forecasts of its tier came true; below that
# an operator would act on more false alarms than real ones.
ACT_HIT_RATE = 0.5
# Templates compared with the playbook patterns: enough to cover an issue's groups and its top messages.
MAX_TEMPLATES = 5
# Log lines and model drivers shown per card: enough to check the claim, short enough to read.
SHOWN = 3
# Window of the issue's groups when no region is marked: the same 6 hours as store.actions.
DEFAULT_WINDOW_S = 6 * 3600
# Evidence rows fetched per moment; the card keeps the ones of its own category.
EVIDENCE_ROWS = 20


# ------------------------------------------------------------------ the issue's own log lines and templates
def _window_start(ctx) -> int:
    marked = ctx.start is not None and ctx.start < ctx.asof
    return ctx.start if marked else ctx.asof - DEFAULT_WINDOW_S


def _group_lines(ctx, category: str, keys: list[str]) -> list[dict]:
    """One line per group of the issue: the first line of the group's largest stream of the issue's category,
    in the same window as store.actions, cut at asof."""
    if not keys:
        return []
    window = store.window(ctx.system, _window_start(ctx), ctx.asof, ctx.asof)
    if window["ids"].size == 0:
        return []
    streams = store.streams(ctx.system)
    component_of = {group["key"]: group["comp"] for group in window["groups"]}
    same_category = streams.category[window["ids"]] == category
    out = []
    for key in keys:
        if key not in component_of:
            continue
        members = np.flatnonzero((window["comp"] == component_of[key]) & same_category)
        if members.size:
            out.append(_largest_stream_line(ctx.system, window, streams, key, members))
    return out


def _largest_stream_line(system: str, window: dict, streams, key: str, members: np.ndarray) -> dict:
    largest = int(members[np.argmax(window["lines"][members])])
    stream = int(window["ids"][largest])
    info = store.tpl_info(system, int(streams.tpl[stream]))
    return {"group": key, "line_no": int(streams.first_line[stream]), "tpl": int(streams.tpl[stream]),
            "template": info["template"], "component": info["component"], "entity": str(streams.entity[stream]),
            "start": int(window["start"][largest]), "lines": int(window["lines"][largest])}


def _issue_templates(system: str, category: str, evidence_rows: list[dict], group_lines: list[dict]) -> list[dict]:
    """Top templates of the issue, all of its own category: the largest stream of each of its groups, then the
    window's messages of this category above their usual rate (store.evidence). Never another category's."""
    templates = store.templates(system)
    candidates = [int(line["tpl"]) for line in group_lines]
    candidates += [int(row["tpl"]) for row in evidence_rows if row["category"] == category]
    out, seen = [], set()
    for tpl in candidates:
        if tpl in seen or tpl not in templates or len(out) >= MAX_TEMPLATES:
            continue
        seen.add(tpl)
        out.append({"tpl": tpl, "template": templates[tpl]["template"], "component": templates[tpl]["component"]})
    return out


# ------------------------------------------------------------------ card fields
def _predicted(pred: dict, forecast: dict, row: dict, horizon: int) -> tuple[dict, dict]:
    """The predicted_incident and risk fields."""
    linked = "forecast" in row.get("sources", [])
    if pred.get("available"):
        forecast_at, horizon_min, tier, probability = pred["at"], pred["horizon"], pred["tier"], pred["probability"]
        source = "Prediction Agent"
    elif not pred and (forecast or {}).get("available"):
        forecast_at, horizon_min, tier, probability = forecast["at"], horizon, forecast["tier"], forecast["probability"]
        source = "forecast tool (Prediction Agent not run)"
    else:
        why = "no forecast at this moment" if pred else "Prediction Agent not run"
        return ({"available": False, "linked": linked, "text": f"No predicted incident: {why}"},
                {"level": "Not available", "score": None, "source": why, "issue_priority": row["priority"]})
    link = ("this issue is among the forecast's evidence or drivers" if linked else
            "this issue is observed now and not named by the forecast")
    text = f"A new incident within {store._dur(horizon_min)} of {store._fmt(forecast_at)[11:]} (system-wide forecast); {link}"
    return ({"available": True, "forecast_at": int(forecast_at), "horizon_min": int(horizon_min), "linked": linked,
             "text": text},
            {"level": tier, "score": probability, "source": source, "issue_priority": row["priority"]})


def _group_line_item(line: dict, category: str, kind: str) -> dict:
    template = (line["template"] or "")[:90]
    text = (f"line {line['line_no']:,}: \"{template}\" on {kind} {line['entity']}, first line of a run of "
            f"{line['lines']:,} from {store._fmt(line['start'])[11:]} (group {line['group']})")
    return {"line_no": line["line_no"], "template": line["template"], "category": category, "group": line["group"],
            "entity": line["entity"], "start": line["start"], "lines": line["lines"], "same_category": True,
            "text": text}


def _evidence_line_item(row: dict, category: str) -> dict:
    text = (f"line {row['example_line_no']:,} (first of its type): \"{row['template'][:90]}\", "
            f"{row['last_hour']:,} in the last hour, {row['ratio']}x its usual rate")
    return {"line_no": row["example_line_no"], "template": row["template"], "category": row["category"],
            "last_hour": row["last_hour"], "usual_per_hour": row["usual_per_hour"], "ratio": row["ratio"],
            "same_category": row["category"] == category, "text": text}


def _driver_items(pred: dict, category: str) -> list[dict]:
    """Up to SHOWN positive Shapley drivers, those of the issue's category first."""
    positive = [driver for driver in pred.get("drivers", []) if driver.get("contribution", 0) > 0]
    picked = [driver for driver in positive if driver.get("category") == category][:SHOWN] or positive[:SHOWN]
    return [{"feature": driver["feature"], "short": driver["short"], "value_text": driver["value_text"],
             "contribution": driver["contribution"], "category": driver.get("category"),
             "text": f"{driver['short']}: {driver['value_text']} (+{driver['contribution']:.3f} to the risk score)"}
            for driver in picked]


def _evidence(category: str, evidence_rows: list[dict], pred: dict, group_lines: list[dict], kind: str) -> dict:
    """Log lines (the issue's own groups first, then its category's messages above their usual rate) and drivers.
    The window's top lines of other categories appear only when the issue has no line of its own."""
    same = [row for row in evidence_rows if row["category"] == category]
    if same:
        rows = same[:SHOWN]
    else:
        rows = [] if group_lines else evidence_rows[:2]
    lines = [_group_line_item(line, category, kind) for line in group_lines[:SHOWN]]
    lines += [_evidence_line_item(row, category) for row in rows]
    drivers = _driver_items(pred, category)
    drivers_note = None if drivers else ("Prediction Agent not run" if not pred else "no positive Shapley driver")
    if same or group_lines:
        lines_note = None
    elif rows:
        lines_note = "no message of this category above its usual rate; the window's top lines are shown"
    else:
        lines_note = "no message above its usual rate in the hour before"
    return {"lines": lines, "drivers": drivers, "drivers_note": drivers_note, "lines_note": lines_note}


def _root_cause(category: str, corr: dict, kind: str) -> dict:
    """The Correlation Agent's root-cause candidate for the largest incident this category is part of."""
    if "incidents" not in corr:
        return {"identified": False, "text": "None identified (Correlation Agent not run)"}
    incidents = [incident for incident in corr["incidents"] if incident.get("root_cause") and
                 (incident["root_cause"]["category"] == category or category in incident.get("categories", []))]
    if not incidents:
        return {"identified": False, "text": "None identified"}
    incident = max(incidents, key=lambda item: item["entities"])
    cause = incident["root_cause"]
    plural = "s" if incident["entities"] != 1 else ""
    text = (f"{cause['name']} came first in incident {incident['key']} ({incident['name'].lower()} on "
            f"{incident['entities']} {kind}{plural}): first seen on {cause['first_entity']} at "
            f"{store._fmt(cause['first_seen'])[11:]}")
    confidence = {"level": "Not measured", "method": "temporal precedence",
                  "text": (f"ranked by which category came first and how often it preceded others on the same "
                           f"{kind}; association in time and place, not proven cause")}
    return {"identified": True, "category": cause["category"], "name": cause["name"], "incident": incident["key"],
            "first_entity": cause["first_entity"], "first_seen": int(cause["first_seen"]),
            "first_line": cause["first_line"], "why": cause.get("why", []), "text": text, "confidence": confidence}


def _time_to_failure(pred: dict) -> dict:
    """The Prediction Agent's time-to-incident view, always labelled as an estimate."""
    view = pred.get("time_to_incident") if pred.get("available") else None
    if not view:
        why = "Prediction Agent not run" if not pred else "no forecast at this moment"
        return {"estimate": True, "within_min": None, "tier": None, "text": f"Estimate not available ({why})"}
    return {"estimate": True, "within_min": view.get("within_min"), "tier": view.get("tier"),
            "text": f"Estimate: {view['text']}",
            "basis": "the shortest horizon (30 min, 1 h, 2 h, 6 h) whose forecast is High, else Medium"}


def _recovery(measured: dict | None, chosen: dict) -> dict:
    """Measured recovery time when there is one, else the playbook's text marked as not measured."""
    if measured:
        return {"measured": True, "median_min": measured["median_min"], "p75_min": measured["p75_min"],
                "runs": measured["runs"], "text": measured["text"]}
    return {"measured": False,
            "text": f"Not measured (too few past runs before now). Playbook: {chosen['recovery_estimate']}"}


def _measured_rates(confidence: dict) -> tuple[float | None, float | None]:
    """Hit rate of the forecast's tier and the overall incident rate, when the confidence is a measured forecast."""
    if (confidence or {}).get("kind") != "forecast":
        return None, None
    return confidence.get("hit_rate"), confidence.get("base_rate")


def _act_text(actions: list[dict]) -> str:
    if not actions:
        return "Act: follow the checks of the playbook entry."
    first = actions[0]
    return f"Act: {first['text']}" + (" (needs approval)." if first["needs_approval"] else ".")


def _monitor_text(actions: list[dict]) -> str:
    look = next((step for step in actions if step["tier"] == "investigate"), None)
    hold = next((step for step in actions if step["needs_approval"]), None)
    text = "Monitor and verify: " + (look["text"] if look else "watch the trend")
    if hold:
        text += f". Hold \"{hold['text']}\" until the evidence is confirmed"
    return text + "."


def _wording(row: dict, confidence: dict, actions: list[dict]) -> dict:
    """"act" for an issue observed now, or for a forecast-only issue whose tier's measured hit rate reaches
    ACT_HIT_RATE; "monitor and verify" otherwise. Forecast cards carry the hit rate and the overall rate."""
    observed = "observed" in row.get("sources", [])
    hit_rate, base_rate = _measured_rates(confidence)
    reliable = hit_rate is not None and hit_rate >= ACT_HIT_RATE
    rates = ("" if hit_rate is None else
             f"{hit_rate:.0%} of past forecasts of this tier came true (all moments: {base_rate:.0%})")
    if observed:
        verb, rule = "act", "observed now" + (f"; {rates}" if rates else "")
    elif reliable:
        verb, rule = "act", f"forecast only; {rates}, at least {ACT_HIT_RATE:.0%}"
    else:
        measured = rates or "no measured hit rate for this forecast"
        verb, rule = "monitor and verify", f"forecast only; {measured}; acting needs {ACT_HIT_RATE:.0%}"
    text = _act_text(actions) if verb == "act" else _monitor_text(actions)
    return {"verb": verb, "text": text, "rule": rule, "hit_rate": hit_rate, "base_rate": base_rate,
            "act_hit_rate": ACT_HIT_RATE}


def _priority(row: dict, impact: dict, chosen: dict) -> dict:
    """risk x impact / effort on the scales of PRIORITY_SCALES."""
    risk = PRIORITY_SCALES["risk"].get(row["priority"], 1)
    reach = PRIORITY_SCALES["impact"].get(impact.get("level"), 1)
    effort = PRIORITY_SCALES["effort"].get(chosen["effort"], 2)
    return {"score": round(risk * reach / effort, 2), "formula": "risk x impact / effort",
            "risk": {"label": row["priority"], "value": risk}, "impact": {"label": impact.get("level"), "value": reach},
            "effort": {"label": chosen["effort"], "value": effort}}


# ------------------------------------------------------------------ one card, all cards
def _match_issue(ctx, row: dict, full: dict, evidence_rows: list[dict]) -> tuple[dict, str, list[dict]]:
    """The playbook match, the issue's component and its own log lines."""
    category = row["category"]
    groups = full.get("groups") or row.get("groups") or []
    keys = [group["key"] if isinstance(group, dict) else group for group in groups]
    group_lines = _group_lines(ctx, category, keys)
    templates = _issue_templates(ctx.system, category, evidence_rows, group_lines)
    component = matcher.issue_component(category, [item["component"] for item in templates])
    vectors = matcher.template_vectors(ctx.system, [item["tpl"] for item in templates]) if templates else None
    found = matcher.match(category, component, vectors, [item["template"] for item in templates])
    if found["similarity"] is None and found["step"] != "fallback":
        found["note"] = ("no log line of this category in the window to compare with; matched on category only"
                         if not templates else "template embeddings not available; matched on category only")
    return found, component, group_lines


def _playbook_field(found: dict) -> dict:
    chosen = found["entry"]
    checks, checks_from = matcher.checks_for(chosen)
    match_keys = ("step", "similarity", "template", "threshold", "closest", "note")
    return {"id": chosen["id"], "origin": chosen.get("origin"), "pattern": chosen["pattern"],
            "effort": chosen["effort"], "component": chosen["component"], "reviewed": bool(chosen.get("reviewed")),
            "checks": checks, "checks_from": checks_from, "match": {key: found.get(key) for key in match_keys}}


def build_card(ctx, row: dict, full: dict, pred: dict, corr: dict, forecast: dict, evidence_rows: list[dict],
               warning: dict | None = None) -> dict:
    """The card of one issue (one Recommendation Agent row); `full` is the same issue's store.actions row."""
    system, category = ctx.system, row["category"]
    kind = store.ENTITY_KIND[system]
    found, component, group_lines = _match_issue(ctx, row, full, evidence_rows)
    chosen = found["entry"]
    actions = [{"step": number, "text": step["text"], "tier": step["tier"],
                "needs_approval": bool(step["needs_approval"]),
                "approval": "Needs approval" if step["needs_approval"] else "No approval needed"}
               for number, step in enumerate(chosen["actions"], start=1)]
    predicted, risk = _predicted(pred, forecast, row, ctx.horizon)
    impact = dict(row["impact"])
    confidence = row["confidence"]
    card = {
        "id": f"{system}:{category}:{ctx.asof}", "asof": ctx.asof, "category": category, "title": row["title"],
        "component": component, "sources": row.get("sources", []), "entities": row.get("entities", [])[:8],
        "entity_count": row.get("entity_count", 0), "groups": row.get("groups", []), "why": row.get("why", []),
        "predicted_incident": predicted, "risk": risk,
        "evidence": _evidence(category, evidence_rows, pred, group_lines, kind),
        "root_cause": _root_cause(category, corr, kind),
        "actions": actions,
        "playbook": _playbook_field(found),
        "impact": impact,
        "time_to_failure": _time_to_failure(pred),
        "expected_recovery": _recovery(row.get("expected_recovery"), chosen),
        "confidence": confidence,
        "wording": _wording(row, confidence, actions),
        "priority": _priority(row, impact, chosen),
        "first_warning": first_warning.for_issue(warning, category),
    }
    card["headline"] = f"{row['title']}: {card['wording']['verb']}"
    return card


def build_cards(ctx, rows: list[dict], full_rows: list[dict], pred: dict | None, corr: dict | None,
                forecast: dict | None, warning: dict | None = None) -> list[dict]:
    """One card per issue (Recommendation Agent row), sorted by priority (highest first, ties keep row order)."""
    pred, corr = pred or {}, corr or {}
    full_by_category = {row["category"]: row for row in full_rows}
    evidence_at: dict[int, list[dict]] = {}
    cards = []
    for row in rows:
        # forecast-linked issues take their evidence at the forecast (the moment of the Shapley drivers)
        linked = pred.get("available") and "forecast" in row.get("sources", [])
        moment = int(pred["at"] if linked else ctx.asof)
        if moment not in evidence_at:
            evidence_at[moment] = store.evidence(ctx.system, moment, top=EVIDENCE_ROWS)
        full = full_by_category.get(row["category"], {})
        cards.append(build_card(ctx, row, full, pred, corr, forecast or {}, evidence_at[moment], warning))
    order = sorted(range(len(cards)), key=lambda index: (-cards[index]["priority"]["score"], index))
    ranked = [cards[index] for index in order]
    for rank, card in enumerate(ranked, start=1):
        card["priority"]["rank"] = rank
    return ranked
