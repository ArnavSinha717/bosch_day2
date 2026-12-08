"""Correlation Agent as an investigation (Build 1).

A small agentic loop decides what to look at, how far back to go and when it has enough (graph.py); deterministic
tools supply every fact (tools.py); two deterministic nodes rank the root causes (ranking.py) and select the
evidence for the final report (report.py). Without an LLM key the rule controller decides (controller.py).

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
SEV = ["info", "warning", "error", "fatal"]


def _incident(system: str, i: dict, root_cause: dict | None) -> dict:
    """An incident in the original agent's shape (read by the Prediction and Recommendation agents)."""
    return {"key": i["key"], "category": i["category"], "name": i["name"], "start": i["start"], "end": i["end"],
            "ongoing": i["ongoing"], "duration_min": i["duration_min"], "entities": i["entities"], "lines": i["lines"],
            "severity": i["severity"], "impact": store.impact_of(system, i["entities"], i["severity"]),
            "categories": sorted(i["category_lines"], key=lambda c: -i["category_lines"][c]),
            "services": i["services"], "dependencies": i["dependencies"], "locations": i["locations"],
            "main": i["main"], "root_cause": root_cause}


def _heuristic_rc(i: dict) -> dict | None:
    by = {c["category"]: c for c in i["categories"]}
    c = by.get(i["candidates"][0]) if i["candidates"] else None
    return None if not c else {"category": c["category"], "name": c["name"], "why": c["why"],
                               "first_entity": c["first_entity"], "first_seen": c["first_seen"],
                               "first_line": c["first_line"], "source": "evidence-graph heuristic"}


def result_from_state(ctx: Ctx, st: dict, t0: float, cfg: dict | None = None) -> dict:
    cfg = cfg or CONFIG
    rep = st["report"]
    kind = store.ENTITY_KIND[ctx.system]
    R = st["regions"][st["main_region"]]
    g = st["graphs"].get(st["main_region"])
    span = (g["start"], g["end"]) if g else (R["start"], R["end"])
    tb = Toolbox(ctx.system, ctx.asof, ctx.horizon, cfg)
    G = (tb.get("build_evidence_graph", *span) or {}).get("full") or {"incidents": [], "groups_total": 0, "entities": 0,
                                                                      "active_significant": 0, "small_active": 0}
    rc = rep["root_cause"]
    incidents = []
    for i in G["incidents"]:
        if i["main"]:
            r = None if not rc else {"category": rc["category"], "name": rc["name"],
                                     "why": [s["text"] for s in rep["supporting"]][:3], "first_entity": rc["first_entity"],
                                     "first_seen": rc["first_seen"], "first_line": rc["first_line"], "score": rc["score"],
                                     "confidence": rc["confidence"], "source": "investigation"}
        else:
            r = _heuristic_rc(i)
        incidents.append(_incident(ctx.system, i, r))
    trace = list(st["trace"])
    a = time.perf_counter()
    H = None
    try:
        H = store.service_health(ctx.system, ctx.asof)
        status = "ok"
    except Exception as e:
        status = f"error: {e}"
    hot = [s for s in (H or {}).get("services", []) if s["status"] in ("critical", "warning")][:4]
    trace.append({"step": None, "decided_by": "context", "reason": "Service health for the context panel.",
                  "tool": "service_health", "args": {"asof": ctx.asof}, "ms": round((time.perf_counter() - a) * 1000, 1),
                  "cached": False, "repeat": False, "status": status, "agent": "correlation",
                  "summary": f"{len(hot)} unhealthy services", "result": f"{len(hot)} unhealthy services"})
    inc = rep["incident"]
    conf = rep["confidence"]["level"]
    inv = rep["investigation"]
    if rc:
        headline = (f"Root cause: {rc['name'].lower()} ({conf} confidence, score {rc['score']:.2f}) of "
                    f"{inc['title'].lower()}")
    elif inc:
        headline = f"Insufficient evidence for a root cause of {inc['title'].lower()}"
    else:
        headline = "Insufficient evidence: no significant error-level incident overlaps the latest anomaly or is active"
    findings = []
    if rc:
        findings += [s["text"] for s in rep["supporting"][1:3]]
        if rep["contradicting"]:
            findings.append("Against: " + rep["contradicting"][0]["text"])
        if rep["alternatives"]:
            findings.append("Alternatives: " + ", ".join(f"{x['name'].lower()} {x['score']:.2f}" for x in rep["alternatives"][:3]))
    else:
        findings += inv.get("open_questions", [])[:2]
    findings.append(f"{inv['steps']} investigation step{'s' if inv['steps'] != 1 else ''} by the "
                    f"{'/'.join(inv['decided_by'])} controller, {inv['lookback_h']:g} h look-back; {inv['stop_reason'] or ''}")
    evidence = []
    for i in incidents[:3]:
        evidence.append({"kind": "group", "id": i["key"], "label": f"{i['name']} on {i['entities']} {kind}(s)",
                         "link": {"page": "incidents", "g": i["key"], "tab": "graph"}})
    if rc:
        evidence.append({"kind": "line", "id": rc["first_line"], "label": f"first {rc['name'].lower()} line, on {rc['first_entity']}",
                         "link": {"page": "incidents", "g": inc["key"], "tab": "lanes"}})
    output = {"window": [int(span[0]), int(span[1])], "groups_total": G["groups_total"],
              "active_groups": G["active_significant"], "small_active": G.get("small_active", 0), "entities": G["entities"],
              "incidents": incidents, "services": hot, "service_counts": (H or {}).get("counts"), "report": rep}
    return {"agent": "correlation", "name": NAME, "role": ROLE, "status": "ok", "inputs": ctx.as_dict(),
            "ms": round((time.perf_counter() - t0) * 1000, 1), "headline": headline, "findings": findings[:4],
            "output": output, "evidence": evidence, "trace": trace}


def run(ctx: Ctx, upstream: dict | None = None, controller=None, cfg: dict | None = None) -> dict:
    t0 = time.perf_counter()
    try:
        st = investigate(ctx.system, ctx.asof, ctx.horizon, ctx.start, controller=controller, cfg=cfg)
        return result_from_state(ctx, st, t0, cfg)
    except Exception as e:  # never leave the pipeline without a correlation result
        err = f"{type(e).__name__}: {e}"
        res = _original.run(ctx, upstream)
        res["trace"].insert(0, {"step": 0, "decided_by": "fallback", "agent": "correlation", "tool": "investigation",
                                "args": {"asof": ctx.asof}, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                "status": f"error: {err}", "cached": False, "repeat": False,
                                "reason": "The investigation raised; the original Correlation Agent answered instead.",
                                "summary": "investigation failed; fell back to the original Correlation Agent",
                                "result": "investigation failed; fell back to the original Correlation Agent"})
        res["output"]["investigation_error"] = err
        res["findings"] = (res["findings"] + ["Investigation failed; this is the original Correlation Agent's answer."])[:4]
        return res
