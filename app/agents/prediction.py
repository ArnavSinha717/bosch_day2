"""Prediction Agent: scores the risk of a new incident at every horizon with the fold-consistent LightGBM models,
names the risk patterns (error spike, resource saturation, rising timeouts, ...), measures confidence from past
forecasts and links the risk to incidents the Correlation Agent found. For BGL it adds the node watchlist and the
pattern warnings.

Reads only app.store tools, each with the replay time, so nothing after it is visible. Returns the agent result of
app.agents.base.Run.result: headline, findings, output (the forecast, its drivers, evidence, the watchlist and the
pattern warnings) and evidence references.
"""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run

NAME = "Prediction Agent"
ROLE = ("Predicts a new incident within each horizon, scores it High / Medium / Low with calibrated "
        "probabilities, names the risk patterns and explains the score with Shapley contributions and log evidence")
TOOLS = ["risk_brief", "risk_at", "risk_series", "node_watchlist", "pattern_warnings"]
TOP_DRIVERS = 5            # positive Shapley drivers kept in the output
EVIDENCE_REFS = 3          # drivers and templates each linked as evidence


# ------------------------------------------------------------------ trace summaries of the tool calls
def _summarise_brief(brief: dict) -> str:
    return ", ".join(f"{h['horizon_min']}m {h.get('tier', 'n/a')}" for h in brief["horizons"])


def _summarise_series(series: dict) -> str:
    return f"{len(series['e'])} forecasts, {len(series['alarm_episodes'])} alarm episode(s)"


def _summarise_risk(risk: dict) -> str:
    return f"{risk['tier']} p={risk['probability']:.3f}" if risk["available"] else "unavailable"


def _summarise_previous_risk(risk: dict) -> str:
    return f"last sample: {risk['tier']} p={risk['probability']:.3f}" if risk["available"] else "unavailable"


def _summarise_watchlist(watchlist: dict) -> str:
    return f"{len(watchlist['nodes'])} nodes" if watchlist["available"] else watchlist["reason"]


def _summarise_patterns(patterns: dict) -> str:
    return f"{len(patterns['warnings'])} warning(s)" if patterns["available"] else patterns["reason"]


# ------------------------------------------------------------------ the agent
def run(ctx: Ctx, upstream: dict | None = None) -> dict:
    """Forecast at the replay time (or at the peak of a marked region), with findings, output and evidence."""
    calls = Run("prediction")
    brief = calls.call("risk_brief", store.risk_brief, ctx.system, ctx.asof, summary=_summarise_brief)
    # with a marked region, forecasts up to one horizon before it are the ones that could have warned about it
    window_start = ctx.start - ctx.horizon * 60 if ctx.start is not None else ctx.lo
    series = calls.call("risk_series", store.risk_series, ctx.system, ctx.horizon, window_start, ctx.asof, ctx.asof,
                        summary=_summarise_series)
    focus, why_focus = _focus(ctx, series)
    risk = _risk_at(calls, ctx, focus)
    watchlist = calls.call("node_watchlist", store.node_watchlist, ctx.system, ctx.asof, summary=_summarise_watchlist)
    patterns = calls.call("pattern_warnings", store.pattern_warnings, ctx.system, ctx.asof,
                          summary=_summarise_patterns)
    if risk is None or not risk["available"]:
        reason = (risk or {}).get("reason", "no forecast")
        output = {"available": False, "reason": reason, "horizons": (brief or {}).get("horizons", []),
                  "window": [window_start, ctx.asof], "watchlist": watchlist, "pattern_warnings": patterns}
        findings = _pattern_line(patterns) + _watch_line(watchlist)
        return calls.result(NAME, ROLE, ctx, f"No forecast at this moment ({reason})", findings, output, [],
                            status="empty")
    drivers = [d for d in risk["shap"]["drivers"] if d["contribution"] > 0][:TOP_DRIVERS]
    linked = _linked_incidents(drivers, risk["evidence"], upstream)
    findings = _findings(ctx, risk, brief, series, linked, watchlist, patterns)
    output = _output(ctx, risk, brief, series, drivers, linked, window_start, why_focus, watchlist, patterns)
    return calls.result(NAME, ROLE, ctx, _headline(ctx, risk), findings, output, _evidence(risk, drivers))


def _focus(ctx: Ctx, series: dict | None) -> tuple[int, str]:
    """The time to explain: the replay time, or the highest forecast when a region is marked."""
    if ctx.start is None or not series or not series["e"]:
        return ctx.asof, "at the cursor"
    peak = max(range(len(series["prob"])), key=lambda i: series["prob"][i])
    return series["e"][peak], "at the highest forecast in the region and the horizon before it"


def _risk_at(calls: Run, ctx: Ctx, focus: int) -> dict | None:
    """The forecast at the focus time, or at the last sample before it when there is none at that time."""
    risk = calls.call("risk_at", store.risk_at, ctx.system, ctx.horizon, focus, summary=_summarise_risk)
    if risk is not None and not risk["available"] and risk.get("previous_sample"):
        risk = calls.call("risk_at", store.risk_at, ctx.system, ctx.horizon, risk["previous_sample"],
                          summary=_summarise_previous_risk)
    return risk


def _linked_incidents(drivers: list[dict], evidence: list[dict], upstream: dict | None) -> list[dict]:
    """Active Correlation Agent incidents sharing a category with the forecast's drivers or evidence."""
    correlation = (upstream or {}).get("correlation") or {}
    risk_categories = {d["category"] for d in drivers if d["category"]} | {e["category"] for e in evidence}
    linked = []
    for incident in correlation.get("output", {}).get("incidents", []):
        shared = risk_categories & set(incident["categories"])
        if shared:
            linked.append({"key": incident["key"], "name": incident["name"], "shared": sorted(shared)})
    return linked


def _findings(ctx: Ctx, risk: dict, brief: dict | None, series: dict | None, linked: list[dict],
              watchlist: dict | None, patterns: dict | None) -> list[str]:
    """Short findings, most important first (the result keeps the first four)."""
    confidence = risk["confidence"]
    findings = [f"{risk['tier']} risk ({risk['probability']:.2f}) of a new incident within {store._dur(ctx.horizon)}; "
                f"confidence {confidence['level'].lower()}: {confidence.get('text', '')}"]
    findings += _pattern_line(patterns)
    findings += _watch_line(watchlist)
    if risk["patterns"]:
        findings.append("Risk patterns: " + ", ".join(f"{p['name']} ({p['top']})" for p in risk["patterns"]))
    time_to_incident = (brief or {}).get("time_to_incident")
    if time_to_incident and time_to_incident.get("within_min") and time_to_incident["within_min"] != ctx.horizon:
        findings.append(f"Across horizons: {time_to_incident['text']}")
    if linked:
        findings.append("Consistent with active incident(s): " + ", ".join(f"{x['name']} ({x['key']})" for x in linked[:2]))
    episodes = (series or {}).get("alarm_episodes", [])
    if episodes:
        latest = store._fmt(episodes[-1]["start"])[11:]
        findings.append(f"{len(episodes)} alarm episode(s) in this window, latest from {latest}")
    onsets = (series or {}).get("onsets", [])
    if onsets:
        warned = sum(1 for o in onsets if o["warned"])
        findings.append(f"{len(onsets)} benchmark incident onset(s) in this window, {warned} warned before onset")
    return findings


def _headline(ctx: Ctx, risk: dict) -> str:
    """Tier, probability and horizon, with the two main risk patterns."""
    prefix = "Peak: " if ctx.start is not None else ""
    headline = f"{prefix}{risk['tier']} risk ({risk['probability']:.2f}) of a new incident within {store._dur(ctx.horizon)}"
    if risk["patterns"]:
        headline += f": {', '.join(p['name'].lower() for p in risk['patterns'][:2])}"
    return headline


def _link(at: int) -> dict:
    return {"page": "prediction", "sel": at}


def _evidence(risk: dict, drivers: list[dict]) -> list[dict]:
    """Evidence references: the forecast, its top drivers and its top templates, each linking to the forecast."""
    at = risk["at"]
    evidence = [{"kind": "forecast", "id": at, "label": f"forecast at {store._fmt(at)[11:]}", "link": _link(at)}]
    for d in drivers[:EVIDENCE_REFS]:
        label = f"{d['short']}: {d['value_text']} (+{d['contribution']:.3f})"
        evidence.append({"kind": "driver", "id": d["feature"], "label": label, "link": _link(at)})
    for e in risk["evidence"][:EVIDENCE_REFS]:
        label = f"{e['template'][:60]} ({e['ratio']}x usual)"
        evidence.append({"kind": "template", "id": e["tpl"], "label": label, "link": _link(at)})
    return evidence


def _output(ctx: Ctx, risk: dict, brief: dict | None, series: dict | None, drivers: list[dict], linked: list[dict],
            window_start: int, why_focus: str, watchlist: dict | None, patterns: dict | None) -> dict:
    """Structured output of the agent, as the Prediction tab reads it."""
    return {"available": True, "at": risk["at"], "focus": why_focus, "window": [window_start, ctx.asof],
            "onsets": (series or {}).get("onsets", []), "tier": risk["tier"], "probability": risk["probability"],
            "alarm": risk["alarm"], "horizon": ctx.horizon, "confidence": risk["confidence"],
            "patterns": risk["patterns"], "time_to_incident": (brief or {}).get("time_to_incident"),
            "horizons": (brief or {}).get("horizons", []), "drivers": drivers, "evidence": risk["evidence"][:4],
            "alarm_episodes": (series or {}).get("alarm_episodes", []), "linked_incidents": linked,
            "model": risk["model"], "consistency": risk["consistency"], "recommendations": risk["recommendations"],
            "watchlist": watchlist, "pattern_warnings": patterns}


# ------------------------------------------------------------------ BGL node watchlist and pattern warnings
def _percent(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _seconds(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f} s"


def _watch_line(watchlist: dict | None) -> list[str]:
    """One finding naming the top nodes of the node watchlist (BGL), with each tier's measured hit rate."""
    if not watchlist or not watchlist.get("available") or not watchlist["nodes"]:
        return []
    top = watchlist["nodes"][:3]
    return [f"Node watchlist ({watchlist['status']}), next 24 h: " + ", ".join(
        f"{n['node']} ({n['tier']}; {_percent(n['hit_rate'])} on test, {_percent(n['hit_rate_val'])} on validation)"
        for n in top)]


def _pattern_line(patterns: dict | None) -> list[str]:
    """One finding for active pattern warnings (BGL): node, error category, expected alert, hit rate and delay."""
    if not patterns or not patterns.get("available") or not patterns["warnings"]:
        return []
    return [f"Pattern warning ({patterns['status']}): " + "; ".join(
        f"{w['node']}: {w['a_category']} {w['minutes_ago']:.0f} min ago, {w['b_alert']} followed within 30 min in "
        f"{_percent(w['hit_rate_test'])} of test cases, median {_seconds(w['median_delay_s_test'])} later"
        for w in patterns["warnings"][:2])]
