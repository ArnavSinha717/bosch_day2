"""Correlation Agent: groups related error events across nodes, services and time into incidents, enriches them
with context (service, location, dependency) and ranks root-cause candidates from the evidence graph.

Reads, up to the replay cursor: the correlated groups of the context's window (store.group_list), the detail and
evidence graph of the most important error-level groups, and service health. Returns the standard agent result
(base.Run.result) whose output.incidents[] (with root_cause) the Prediction and Recommendation agents read.
Since Build 1 the pipeline runs the investigation (app/agents/investigation) instead, which falls back to this agent.
"""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run

NAME = "Correlation Agent"
ROLE = ("Correlates error-like log events across nodes and time into incidents, enriches them with service, "
        "location and dependency context, and ranks root-cause candidates")
TOOLS = ["group_list", "group_detail", "evidence_graph", "service_health"]
SEV = ["info", "warning", "error", "fatal"]

GROUP_LIMIT = 200                 # list every group of the window, not only the 40 the overview shows
ERROR_LEVEL = SEV.index("error")  # an incident has error-level lines or worse
SIGNIFICANT_LINES = 50            # a group this large, or on this many entities, is not a one-off line or two
SIGNIFICANT_ENTITIES = 5
CONTEXT_ITEMS = 4                 # services, dependencies and locations kept per incident: enough for one card line
UNHEALTHY_SHOWN = 4               # unhealthy services in the output, the worst first
UNHEALTHY_IN_FINDINGS = 3         # of those, the ones named in the findings line


def run(ctx: Ctx, upstream: dict | None = None, top: int = 3) -> dict:
    """Correlate the window's error events into incidents and enrich the `top` most important (upstream is unused)."""
    recorder = Run("correlation")
    lo, hi = ctx.lo, ctx.asof
    kind = store.ENTITY_KIND[ctx.system]
    listing = recorder.call("group_list", store.group_list, ctx.system, lo, hi, ctx.asof, limit=GROUP_LIMIT,
                            summary=lambda groups: f"{groups['total_groups']} groups, {groups['entities']} {kind}s")
    if listing is None:
        return recorder.result(NAME, ROLE, ctx, "Correlation failed", [], {}, [], status="error")
    incidents, evidence = [], []
    for group in _incident_groups(listing["shown"])[:top]:
        incident = _incident(recorder, ctx, group)
        incidents.append(incident)
        evidence.extend(_incident_evidence(group, incident, kind))
    health = recorder.call("service_health", store.service_health, ctx.system, ctx.asof, summary=_health_summary)
    unhealthy = [service for service in (health or {}).get("services", [])
                 if service["status"] in ("critical", "warning")][:UNHEALTHY_SHOWN]
    active = [group for group in listing["shown"] if group["ongoing"] and _significant(group)]
    small_active = sum(1 for group in listing["shown"] if group["ongoing"] and not _significant(group))
    findings = _findings(incidents, unhealthy, kind)
    headline = _headline(incidents, len(active), small_active, kind)
    output = {"window": [lo, hi], "groups_total": listing["total_groups"], "active_groups": len(active),
              "small_active": small_active, "entities": listing["entities"], "incidents": incidents,
              "services": unhealthy, "service_counts": (health or {}).get("counts")}
    return recorder.result(NAME, ROLE, ctx, headline, findings, output, evidence)


def _significant(group: dict) -> bool:
    return group["lines"] >= SIGNIFICANT_LINES or group["entities"] >= SIGNIFICANT_ENTITIES


def _importance(group: dict) -> tuple:
    """Sort key: significant before small, ongoing before ended, then more entities, then more lines."""
    return (not _significant(group), not group["ongoing"], -group["entities"], -group["lines"])


def _incident_groups(groups: list[dict]) -> list[dict]:
    """Error-level groups that are not long-running background, most important first."""
    candidates = [group for group in groups if group["max_severity"] >= ERROR_LEVEL and not group["long_running"]]
    candidates.sort(key=_importance)
    return candidates


def _incident(recorder: Run, ctx: Ctx, group: dict) -> dict:
    """One incident: the group's figures, its context (services, dependencies, locations) and root-cause candidate."""
    lo, hi = ctx.lo, ctx.asof
    detail = recorder.call("group_detail", store.group_detail, ctx.system, lo, hi, ctx.asof, group["key"],
                           summary=_detail_summary)
    graph = recorder.call("evidence_graph", store.evidence_graph, ctx.system, lo, hi, ctx.asof, group["key"],
                          summary=_graph_summary)
    context = detail["context"] if detail else {}
    candidate = graph["candidates"][0] if graph and graph["candidates"] else None
    category = group["dominant_category"]
    category_lines = group["category_lines"]
    return {"key": group["key"], "category": category, "name": store.SHORT_CAT.get(category, category),
            "start": group["start"], "end": group["end"], "ongoing": group["ongoing"],
            "duration_min": group["duration_min"], "entities": group["entities"], "lines": group["lines"],
            "severity": group["max_severity"],
            "impact": store.impact_of(ctx.system, group["entities"], group["max_severity"]),
            "categories": sorted(category_lines, key=lambda name: -category_lines[name]),
            "services": [service["service"] for service in context.get("services", [])[:CONTEXT_ITEMS]],
            "dependencies": [dependency["name"] for dependency in context.get("dependencies", [])[:CONTEXT_ITEMS]],
            "locations": context.get("locations", [])[:CONTEXT_ITEMS],
            "root_cause": _root_cause(candidate)}


def _root_cause(candidate: dict | None) -> dict | None:
    if not candidate:
        return None
    return {"category": candidate["category"], "name": candidate["name"], "why": candidate["why"],
            "first_entity": candidate["first_entity"], "first_seen": candidate["first_seen"],
            "first_line": candidate["first_line"]}


def _incident_evidence(group: dict, incident: dict, kind: str) -> list[dict]:
    """Links to the incident's evidence graph and, if there is a root-cause candidate, to its first line."""
    evidence = [{"kind": "group", "id": group["key"], "label": f"{incident['name']} on {group['entities']} {kind}(s)",
                 "link": {"page": "incidents", "g": group["key"], "tab": "graph"}}]
    root_cause = incident["root_cause"]
    if root_cause:
        evidence.append({"kind": "line", "id": root_cause["first_line"],
                         "label": f"first {root_cause['name'].lower()} line, on {root_cause['first_entity']}",
                         "link": {"page": "incidents", "g": group["key"], "tab": "lanes"}})
    return evidence


def _plural(noun: str, count: int) -> str:
    return noun if count == 1 else noun + "s"


def _came_first(incident: dict) -> str | None:
    """'<category> came first' when the root-cause candidate is not the incident's own dominant category."""
    root_cause = incident["root_cause"]
    if root_cause and root_cause["category"] != incident["category"]:
        return f"{root_cause['name'].lower()} came first"
    return None


def _findings(incidents: list[dict], unhealthy: list[dict], kind: str) -> list[str]:
    findings = [_incident_finding(incident, kind) for incident in incidents]
    if unhealthy:
        named = [f"{service['service']} ({service['ratio']:g}× usual)" for service in unhealthy[:UNHEALTHY_IN_FINDINGS]]
        findings.append("Unhealthy services: " + ", ".join(named))
    return findings


def _incident_finding(incident: dict, kind: str) -> str:
    entities = incident["entities"]
    text = f"{incident['name']} on {entities} {_plural(kind, entities)}, {SEV[incident['severity']]}-level"
    if incident["ongoing"]:
        text += " (active)"
    came_first = _came_first(incident)
    if came_first:
        text += f"; {came_first}"
    return text


def _headline(incidents: list[dict], active: int, small_active: int, kind: str) -> str:
    if not incidents:
        return "No error-level incident group in this window"
    leading = incidents[0]
    text = f"{active} significant active {_plural('group', active)}"
    if small_active:
        text += f" (+{small_active} small)"
    text += f"; largest: {leading['name'].lower()} on {leading['entities']} {_plural(kind, leading['entities'])}"
    came_first = _came_first(leading)
    if came_first:
        text += f", {came_first}"
    return text


def _detail_summary(detail: dict) -> str:
    return f"{detail['streams']} streams, {len(detail['context']['services'])} services"


def _graph_summary(graph: dict) -> str:
    if not graph["candidates"]:
        return "no candidate"
    return f"root-cause candidate: {graph['candidates'][0]['name']}"


def _health_summary(health: dict) -> str:
    return f"{health['counts']['critical']} critical, {health['counts']['warning']} warning"
