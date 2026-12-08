"""Correlation Agent as an investigation (Build 1).

A small agentic loop decides what to look at, how far back to go and when it has enough (graph.py); deterministic
tools supply every fact (tools.py); two deterministic nodes rank the root causes (ranking.py) and select the
evidence for the final report (report.py). The language model decides when a key is set (llm_controller.py), the
rule controller otherwise (controller.py).

`run(ctx, upstream)` has the same signature and output shape as app/agents/correlation.py: `output.incidents[]`
with `root_cause` is what the Prediction and Recommendation agents read, unchanged. The investigation's report is
added as `output.report`. If the investigation raises, the original Correlation Agent answers instead and the trace
says so.
"""
from __future__ import annotations

import time

from app import store
from app.agents import correlation as _original
from app.agents.base import Ctx
from app.agents.investigation.config import CONFIG
from app.agents.investigation.graph import investigate
from app.agents.investigation.tools import Toolbox

NAME = "Correlation Agent"
ROLE = ("Investigates the errors before the replay time: decides what to read, how far back to look and when it has "
        "enough, then ranks root-cause candidates of the main incident with evidence for and against")
TOOLS = ["get_historical_data", "build_evidence_graph", "transformer_inference", "finish"]

EMPTY_GRAPH = {"incidents": [], "groups_total": 0, "entities": 0, "active_significant": 0, "small_active": 0}
UNHEALTHY = ("critical", "warning")
MAX_UNHEALTHY_SERVICES = 4      # the context panel has room for four service chips
MAX_WHY = 3                     # supporting texts copied into the incident's root cause
MAX_FINDINGS = 4
MAX_EVIDENCE_GROUPS = 3
FALLBACK_NOTE = "investigation failed; fell back to the original Correlation Agent"


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _incident(system: str, incident: dict, root_cause: dict | None) -> dict:
    """An incident in the original agent's shape (read by the Prediction and Recommendation agents)."""
    by_size = sorted(incident["category_lines"], key=lambda c: -incident["category_lines"][c])
    return {"key": incident["key"], "category": incident["category"], "name": incident["name"],
            "start": incident["start"], "end": incident["end"], "ongoing": incident["ongoing"],
            "duration_min": incident["duration_min"], "entities": incident["entities"], "lines": incident["lines"],
            "severity": incident["severity"],
            "impact": store.impact_of(system, incident["entities"], incident["severity"]),
            "categories": by_size, "services": incident["services"], "dependencies": incident["dependencies"],
            "locations": incident["locations"], "main": incident["main"], "root_cause": root_cause}


def _heuristic_root_cause(incident: dict) -> dict | None:
    """The evidence graph's top candidate, for incidents other than the investigated one."""
    if not incident["candidates"]:
        return None
    by_category = {c["category"]: c for c in incident["categories"]}
    candidate = by_category.get(incident["candidates"][0])
    if not candidate:
        return None
    return {"category": candidate["category"], "name": candidate["name"], "why": candidate["why"],
            "first_entity": candidate["first_entity"], "first_seen": candidate["first_seen"],
            "first_line": candidate["first_line"], "source": "evidence-graph heuristic"}


def _investigated_root_cause(report: dict) -> dict | None:
    """The investigation's root cause in the original agent's shape, or None when it named none."""
    root_cause = report["root_cause"]
    if not root_cause:
        return None
    return {"category": root_cause["category"], "name": root_cause["name"],
            "why": [item["text"] for item in report["supporting"]][:MAX_WHY],
            "first_entity": root_cause["first_entity"], "first_seen": root_cause["first_seen"],
            "first_line": root_cause["first_line"], "score": root_cause["score"],
            "confidence": root_cause["confidence"], "source": "investigation"}


def _main_region_graph(ctx: Ctx, state: dict, cfg: dict) -> tuple[tuple[int, int], dict]:
    """The span of the main region's evidence graph and the full graph, from the tool cache."""
    region = state["regions"][state["main_region"]]
    summary = state["graphs"].get(state["main_region"])
    span = (summary["start"], summary["end"]) if summary else (region["start"], region["end"])
    toolbox = Toolbox(ctx.system, ctx.asof, ctx.horizon, cfg)
    full = (toolbox.get("build_evidence_graph", *span) or {}).get("full") or EMPTY_GRAPH
    return span, full


def _service_health(ctx: Ctx) -> tuple[dict | None, list[dict], dict]:
    """Service health for the context panel, the unhealthy services, and the trace row that read it."""
    started = time.perf_counter()
    health = None
    try:
        health = store.service_health(ctx.system, ctx.asof)
        status = "ok"
    except Exception as e:  # the context panel is optional: report the error, keep the result
        status = f"error: {e}"
    services = (health or {}).get("services", [])
    unhealthy = [s for s in services if s["status"] in UNHEALTHY][:MAX_UNHEALTHY_SERVICES]
    summary = f"{len(unhealthy)} unhealthy services"
    row = {"step": None, "decided_by": "context", "reason": "Service health for the context panel.",
           "tool": "service_health", "args": {"asof": ctx.asof}, "ms": _elapsed_ms(started),
           "cached": False, "repeat": False, "status": status, "agent": "correlation",
           "summary": summary, "result": summary}
    return health, unhealthy, row


def _headline(report: dict) -> str:
    root_cause, incident = report["root_cause"], report["incident"]
    if root_cause:
        return (f"Root cause: {root_cause['name'].lower()} ({report['confidence']['level']} confidence, score "
                f"{root_cause['score']:.2f}) of {incident['title'].lower()}")
    if incident:
        return f"Insufficient evidence for a root cause of {incident['title'].lower()}"
    return "Insufficient evidence: no significant error-level incident overlaps the latest anomaly or is active"


def _findings(report: dict) -> list[str]:
    investigation = report["investigation"]
    findings = []
    if report["root_cause"]:
        findings += [item["text"] for item in report["supporting"][1:3]]
        if report["contradicting"]:
            findings.append("Against: " + report["contradicting"][0]["text"])
        if report["alternatives"]:
            alternatives = ", ".join(f"{a['name'].lower()} {a['score']:.2f}" for a in report["alternatives"][:3])
            findings.append("Alternatives: " + alternatives)
    else:
        findings += investigation.get("open_questions", [])[:2]
    steps = investigation["steps"]
    findings.append(f"{steps} investigation step{'s' if steps != 1 else ''} by the "
                    f"{'/'.join(investigation['decided_by'])} controller, {investigation['lookback_h']:g} h look-back; "
                    f"{investigation['stop_reason'] or ''}")
    return findings[:MAX_FINDINGS]


def _evidence_links(incidents: list[dict], report: dict, kind: str) -> list[dict]:
    """Links for the dashboard: the incident groups, and the root cause's first line."""
    links = [{"kind": "group", "id": i["key"], "label": f"{i['name']} on {i['entities']} {kind}(s)",
              "link": {"page": "incidents", "g": i["key"], "tab": "graph"}} for i in incidents[:MAX_EVIDENCE_GROUPS]]
    root_cause = report["root_cause"]
    if root_cause:
        links.append({"kind": "line", "id": root_cause["first_line"],
                      "label": f"first {root_cause['name'].lower()} line, on {root_cause['first_entity']}",
                      "link": {"page": "incidents", "g": report["incident"]["key"], "tab": "lanes"}})
    return links


def result_from_state(ctx: Ctx, state: dict, started: float, cfg: dict | None = None) -> dict:
    """The agent result (original Correlation Agent shape plus output.report) from a finished investigation."""
    cfg = cfg or CONFIG
    report = state["report"]
    span, full_graph = _main_region_graph(ctx, state, cfg)
    incidents = []
    for incident in full_graph["incidents"]:
        root_cause = _investigated_root_cause(report) if incident["main"] else _heuristic_root_cause(incident)
        incidents.append(_incident(ctx.system, incident, root_cause))
    health, unhealthy, health_row = _service_health(ctx)
    output = {"window": [int(span[0]), int(span[1])], "groups_total": full_graph["groups_total"],
              "active_groups": full_graph["active_significant"], "small_active": full_graph.get("small_active", 0),
              "entities": full_graph["entities"], "incidents": incidents, "services": unhealthy,
              "service_counts": (health or {}).get("counts"), "report": report}
    return {"agent": "correlation", "name": NAME, "role": ROLE, "status": "ok", "inputs": ctx.as_dict(),
            "ms": _elapsed_ms(started), "headline": _headline(report), "findings": _findings(report),
            "output": output, "evidence": _evidence_links(incidents, report, store.ENTITY_KIND[ctx.system]),
            "trace": list(state["trace"]) + [health_row]}


def _fallback(ctx: Ctx, upstream: dict | None, error: str, started: float) -> dict:
    """The original Correlation Agent's answer, with the investigation's failure at the top of the trace."""
    result = _original.run(ctx, upstream)
    result["trace"].insert(0, {"step": 0, "decided_by": "fallback", "agent": "correlation", "tool": "investigation",
                               "args": {"asof": ctx.asof}, "ms": _elapsed_ms(started), "status": f"error: {error}",
                               "cached": False, "repeat": False,
                               "reason": "The investigation raised; the original Correlation Agent answered instead.",
                               "summary": FALLBACK_NOTE, "result": FALLBACK_NOTE})
    result["output"]["investigation_error"] = error
    note = "Investigation failed; this is the original Correlation Agent's answer."
    result["findings"] = (result["findings"] + [note])[:MAX_FINDINGS]
    return result


def run(ctx: Ctx, upstream: dict | None = None, controller=None, cfg: dict | None = None) -> dict:
    """Investigate at ctx.asof; on any failure, answer with the original Correlation Agent."""
    started = time.perf_counter()
    try:
        state = investigate(ctx.system, ctx.asof, ctx.horizon, ctx.start, controller=controller, cfg=cfg)
        return result_from_state(ctx, state, started, cfg)
    except Exception as e:  # never leave the pipeline without a correlation result
        return _fallback(ctx, upstream, f"{type(e).__name__}: {e}", started)
