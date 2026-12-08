"""Recommendation Agent: turns predicted and ongoing issues into ranked next-best actions with confidence (measured
on past forecasts), impact (scope and severity) and expected recovery time (from past runs of the same category).
It only recommends: an operator approves and acts; nothing is executed."""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run

NAME = "Recommendation Agent"
ROLE = ("Ranks remediation actions for predicted and ongoing issues, with next best action, measured confidence, "
        "impact and expected recovery time; never executes anything")
TOOLS = ["actions", "typical_duration"]
IMPACT_RANK = {"High": 0, "Medium": 1, "Low": 2, "Not yet observed": 3}


def run(ctx: Ctx, upstream: dict | None = None, top: int = 5) -> dict:
    R = Run("recommendation")
    A = R.call("actions", store.actions, ctx.system, ctx.horizon, ctx.asof, ctx.start, summary=lambda x: f"{len(x['rows'])} candidate actions")
    if A is None:
        return R.result(NAME, ROLE, ctx, "Recommendation failed", [], {}, [], status="error")
    up = upstream or {}
    corr = (up.get("correlation") or {}).get("output", {})
    pred = (up.get("prediction") or {}).get("output", {})
    rc_of = {}  # category -> the largest upstream incident it is the root-cause candidate of
    for i in corr.get("incidents", []):
        c = (i.get("root_cause") or {}).get("category")
        if c and (c not in rc_of or i["entities"] > rc_of[c]["entities"]):
            rc_of[c] = i
    rows = []
    for a in A["rows"]:
        boost = []
        impact = {k: a["impact"][k] for k in ("level", "scope", "severity", "rule")}
        inc = rc_of.get(a["category"])
        if inc:
            boost.append(f"came first in {inc['name'].lower()} on {inc['entities']} {store.ENTITY_KIND[ctx.system]}(s) ({inc['key']})")
            if IMPACT_RANK.get(inc["impact"], 9) < IMPACT_RANK.get(impact["level"], 9):
                impact.update({"level": inc["impact"], "scope": inc["entities"], "severity": inc["severity"],
                               "via": inc["key"]})
        if pred.get("available") and any(p.get("pattern") and a["category"] in _PATTERN_CATS.get(p["pattern"], ()) for p in pred.get("patterns", [])):
            boost.append("matches a forecast risk pattern")
        rec = a["impact"]["expected_recovery"]
        rows.append({"category": a["category"], "title": a["title"], "next_action": a["next_action"], "action": a["action"],
                     "priority": a["priority"], "sources": a["sources"], "confidence": a["confidence"],
                     "impact": impact,
                     "expected_recovery": rec, "why": (boost + a["reason"])[:4], "checks": a["checks"],
                     "groups": [g["key"] for g in a["groups"]], "entities": a["entities"][:8],
                     "entity_count": impact["scope"] or a.get("entity_count", 0), "boosted": bool(boost)})
    rows.sort(key=lambda x: (store.TIER_RANK.get(x["priority"], 9), not x["boosted"],
                             IMPACT_RANK.get(x["impact"]["level"], 9)))
    rows = rows[:top]
    kind = store.ENTITY_KIND[ctx.system]
    findings = [f"{x['next_action']} ({x['title'].lower()}; {x['priority']} priority, {x['impact']['level'].lower()} impact"
                + (f", typically over within {store._dur(x['expected_recovery']['median_min'])}" if x["expected_recovery"] else "")
                + ")" for x in rows[:3]]
    if rows:
        x = rows[0]
        headline = f"Next best action: {x['next_action'].lower()} ({x['title'].lower()}, {x['entity_count'] or 'system-wide'}" \
                   + (f" {kind}s" if x["entity_count"] else "") + ")"
    else:
        headline = "Nothing to act on at this moment"
    evidence = [{"kind": "action", "id": x["category"], "label": f"{x['title']}: {x['next_action']}",
                 "link": {"page": "actions"}} for x in rows]
    for x in rows:
        for k in x["groups"][:1]:
            evidence.append({"kind": "group", "id": k, "label": f"{x['title']} group {k}",
                             "link": {"page": "incidents", "g": k, "tab": "lanes"}})
    output = {"actions": rows, "forecast": A["forecast"],
              "policy": "suggestions for an operator; LogPulse never restarts, scales or changes anything itself"}
    return R.result(NAME, ROLE, ctx, headline, findings, output, evidence)


# which categories a risk pattern speaks for (inverse of playbook._CAT_PATTERN)
_PATTERN_CATS = {
    "resource_saturation": ("resource_exhaustion",), "latency": ("timeout", "retry_recovery"),
    "hardware": ("hardware_fault", "memory_error"), "kernel": ("kernel_system",),
    "crash_loop": ("process_crash", "service_lifecycle"), "network": ("network_comm", "dependency_service"),
    "storage": ("storage_io", "data_corruption"), "scheduler": ("job_scheduler",),
}
