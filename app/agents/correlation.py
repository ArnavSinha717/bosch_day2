"""Correlation Agent: groups related error events across nodes, services and time into incidents, enriches them
with context (service, location, dependency) and ranks root-cause candidates from the evidence graph."""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run

NAME = "Correlation Agent"
ROLE = ("Correlates error-like log events across nodes and time into incidents, enriches them with service, "
        "location and dependency context, and ranks root-cause candidates")
TOOLS = ["group_list", "group_detail", "evidence_graph", "service_health"]
SEV = ["info", "warning", "error", "fatal"]


def run(ctx: Ctx, upstream: dict | None = None, top: int = 3) -> dict:
    R = Run("correlation")
    lo, hi = ctx.lo, ctx.asof
    kind = store.ENTITY_KIND[ctx.system]
    L = R.call("group_list", store.group_list, ctx.system, lo, hi, ctx.asof, limit=200,
               summary=lambda x: f"{x['total_groups']} groups, {x['entities']} {kind}s")
    if L is None:
        return R.result(NAME, ROLE, ctx, "Correlation failed", [], {}, [], status="error")
    big = lambda g: g["lines"] >= 50 or g["entities"] >= 5  # noqa: E731  (significant: not a one-off line or two)
    gs = [g for g in L["shown"] if g["max_severity"] >= 2 and not g["long_running"]]
    gs.sort(key=lambda g: (not big(g), not g["ongoing"], -g["entities"], -g["lines"]))
    incidents, evidence = [], []
    for g in gs[:top]:
        D = R.call("group_detail", store.group_detail, ctx.system, lo, hi, ctx.asof, g["key"],
                   summary=lambda x: f"{x['streams']} streams, {len(x['context']['services'])} services")
        E = R.call("evidence_graph", store.evidence_graph, ctx.system, lo, hi, ctx.asof, g["key"],
                   summary=lambda x: f"root-cause candidate: {x['candidates'][0]['name']}" if x["candidates"] else "no candidate")
        ctxd = D["context"] if D else {}
        cand = E["candidates"][0] if E and E["candidates"] else None
        inc = {"key": g["key"], "category": g["dominant_category"], "name": store.SHORT_CAT.get(g["dominant_category"], g["dominant_category"]),
               "start": g["start"], "end": g["end"], "ongoing": g["ongoing"], "duration_min": g["duration_min"],
               "entities": g["entities"], "lines": g["lines"], "severity": g["max_severity"],
               "impact": store.impact_of(ctx.system, g["entities"], g["max_severity"]),
               "categories": sorted(g["category_lines"], key=lambda c: -g["category_lines"][c]),
               "services": [s["service"] for s in ctxd.get("services", [])[:4]],
               "dependencies": [d["name"] for d in ctxd.get("dependencies", [])[:4]],
               "locations": ctxd.get("locations", [])[:4],
               "root_cause": ({"category": cand["category"], "name": cand["name"], "why": cand["why"],
                               "first_entity": cand["first_entity"], "first_seen": cand["first_seen"],
                               "first_line": cand["first_line"]} if cand else None)}
        incidents.append(inc)
        evidence.append({"kind": "group", "id": g["key"], "label": f"{inc['name']} on {g['entities']} {kind}(s)",
                         "link": {"page": "incidents", "g": g["key"], "tab": "graph"}})
        if cand:
            evidence.append({"kind": "line", "id": cand["first_line"],
                             "label": f"first {cand['name'].lower()} line, on {cand['first_entity']}",
                             "link": {"page": "incidents", "g": g["key"], "tab": "lanes"}})
    H = R.call("service_health", store.service_health, ctx.system, ctx.asof,
               summary=lambda x: f"{x['counts']['critical']} critical, {x['counts']['warning']} warning")
    hot = [s for s in (H or {}).get("services", []) if s["status"] in ("critical", "warning")][:4]
    active = [g for g in L["shown"] if g["ongoing"] and big(g)]
    small = sum(1 for g in L["shown"] if g["ongoing"] and not big(g))
    findings = []
    for inc in incidents:
        rc = inc["root_cause"]
        findings.append(f"{inc['name']} on {inc['entities']} {kind}{'s' if inc['entities'] != 1 else ''}, {SEV[inc['severity']]}-level"
                        f"{' (active)' if inc['ongoing'] else ''}"
                        + (f"; {rc['name'].lower()} came first" if rc and rc["category"] != inc["category"] else ""))
    if hot:
        findings.append("Unhealthy services: " + ", ".join(f"{s['service']} ({s['ratio']:g}× usual)" for s in hot[:3]))
    if incidents:
        top_i = incidents[0]
        rc = top_i["root_cause"]
        headline = (f"{len(active)} significant active group{'s' if len(active) != 1 else ''}"
                    + (f" (+{small} small)" if small else "") + f"; largest: {top_i['name'].lower()} on "
                    f"{top_i['entities']} {kind}{'s' if top_i['entities'] != 1 else ''}" + (f", {rc['name'].lower()} came first" if rc and rc["category"] != top_i["category"] else ""))
    else:
        headline = "No error-level incident group in this window"
    output = {"window": [lo, hi], "groups_total": L["total_groups"], "active_groups": len(active), "small_active": small,
              "entities": L["entities"], "incidents": incidents, "services": hot,
              "service_counts": (H or {}).get("counts")}
    return R.result(NAME, ROLE, ctx, headline, findings, output, evidence)
