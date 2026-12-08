"""Recommendation Agent: turns predicted and ongoing issues into ranked next-best actions and one fixed-format card
per action.

Reads the store's candidate actions (store.actions: categories the forecast points to, and error groups seen
recently), the Correlation and Prediction Agents' outputs when the pipeline ran them, and the first forecast
warning (app/recommend/first_warning.py). Returns the agent result: action rows with measured confidence, impact
and expected recovery time, plus the cards (app/recommend/card.py). It only recommends: an operator approves and
acts; nothing is executed.
"""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run
from app.recommend import card as cards
from app.recommend import first_warning

NAME = "Recommendation Agent"
ROLE = ("Ranks remediation actions for predicted and ongoing issues, with next best action, measured confidence, "
        "impact and expected recovery time; never executes anything")
TOOLS = ["actions", "typical_duration", "first_warning", "playbook_cards"]
POLICY = "suggestions for an operator; LogPulse never restarts, scales or changes anything itself"
IMPACT_RANK = {"High": 0, "Medium": 1, "Low": 2, "Not yet observed": 3}
UNRANKED = 9           # rank of a label missing from a ranking table: after every known label
MAX_WHY = 4            # reasons kept per row: the boosts first, then the store's reasons
MAX_ENTITIES = 8       # entities named per row
MAX_FINDINGS = 3       # rows summarised in the findings

# Which categories a risk pattern speaks for (the inverse of lp2.playbook._CAT_PATTERN).
PATTERN_CATEGORIES = {
    "resource_saturation": ("resource_exhaustion",), "latency": ("timeout", "retry_recovery"),
    "hardware": ("hardware_fault", "memory_error"), "kernel": ("kernel_system",),
    "crash_loop": ("process_crash", "service_lifecycle"), "network": ("network_comm", "dependency_service"),
    "storage": ("storage_io", "data_corruption"), "scheduler": ("job_scheduler",),
}


def _root_cause_incidents(corr: dict) -> dict[str, dict]:
    """Category -> the largest upstream incident whose root-cause candidate is that category."""
    largest: dict[str, dict] = {}
    for incident in corr.get("incidents", []):
        category = (incident.get("root_cause") or {}).get("category")
        if category and (category not in largest or incident["entities"] > largest[category]["entities"]):
            largest[category] = incident
    return largest


def _matches_forecast_pattern(pred: dict, category: str) -> bool:
    """True when one of the forecast's risk patterns speaks for this category."""
    if not pred.get("available"):
        return False
    return any(pattern.get("pattern") and category in PATTERN_CATEGORIES.get(pattern["pattern"], ())
               for pattern in pred.get("patterns", []))


def _agent_row(candidate: dict, incident: dict | None, pred: dict, kind: str) -> dict:
    """One action row: the store's candidate, boosted when an upstream agent points to its category."""
    boost = []
    impact = {key: candidate["impact"][key] for key in ("level", "scope", "severity", "rule")}
    if incident:
        boost.append(f"came first in {incident['name'].lower()} on {incident['entities']} {kind}(s) "
                     f"({incident['key']})")
        if IMPACT_RANK.get(incident["impact"], UNRANKED) < IMPACT_RANK.get(impact["level"], UNRANKED):
            impact.update({"level": incident["impact"], "scope": incident["entities"],
                           "severity": incident["severity"], "via": incident["key"]})
    if _matches_forecast_pattern(pred, candidate["category"]):
        boost.append("matches a forecast risk pattern")
    return {"category": candidate["category"], "title": candidate["title"], "next_action": candidate["next_action"],
            "action": candidate["action"], "priority": candidate["priority"], "sources": candidate["sources"],
            "confidence": candidate["confidence"], "impact": impact,
            "expected_recovery": candidate["impact"]["expected_recovery"],
            "why": (boost + candidate["reason"])[:MAX_WHY], "checks": candidate["checks"],
            "groups": [group["key"] for group in candidate["groups"]],
            "entities": candidate["entities"][:MAX_ENTITIES],
            "entity_count": impact["scope"] or candidate.get("entity_count", 0), "boosted": bool(boost)}


def _rank_key(row: dict) -> tuple:
    """Forecast tier first, then boosted rows, then higher impact."""
    return (store.TIER_RANK.get(row["priority"], UNRANKED), not row["boosted"],
            IMPACT_RANK.get(row["impact"]["level"], UNRANKED))


def _findings(rows: list[dict]) -> list[str]:
    out = []
    for row in rows[:MAX_FINDINGS]:
        recovery = row["expected_recovery"]
        typical = f", typically over within {store._dur(recovery['median_min'])}" if recovery else ""
        out.append(f"{row['next_action']} ({row['title'].lower()}; {row['priority']} priority, "
                   f"{row['impact']['level'].lower()} impact{typical})")
    return out


def _headline(rows: list[dict], kind: str) -> str:
    if not rows:
        return "Nothing to act on at this moment"
    top = rows[0]
    scope = f"{top['entity_count']} {kind}s" if top["entity_count"] else "system-wide"
    return f"Next best action: {top['next_action'].lower()} ({top['title'].lower()}, {scope})"


def _evidence(rows: list[dict]) -> list[dict]:
    """Evidence references: every action, then the first group of each action."""
    out = [{"kind": "action", "id": row["category"], "label": f"{row['title']}: {row['next_action']}",
            "link": {"page": "actions"}} for row in rows]
    for row in rows:
        for key in row["groups"][:1]:
            out.append({"kind": "group", "id": key, "label": f"{row['title']} group {key}",
                        "link": {"page": "incidents", "g": key, "tab": "lanes"}})
    return out


def run(ctx: Ctx, upstream: dict | None = None, top: int = 5, with_first_warning: bool = True) -> dict:
    """Run the agent at ctx. `upstream` holds the pipeline's earlier results; with_first_warning=False skips the
    first-warning lookup (used when that lookup itself runs the agent at an earlier moment)."""
    agent_run = Run("recommendation")
    candidates = agent_run.call("actions", store.actions, ctx.system, ctx.horizon, ctx.asof, ctx.start,
                                summary=lambda found: f"{len(found['rows'])} candidate actions")
    if candidates is None:
        return agent_run.result(NAME, ROLE, ctx, "Recommendation failed", [], {}, [], status="error")
    upstream = upstream or {}
    corr = (upstream.get("correlation") or {}).get("output", {})
    pred = (upstream.get("prediction") or {}).get("output", {})
    root_causes = _root_cause_incidents(corr)
    kind = store.ENTITY_KIND[ctx.system]
    rows = [_agent_row(candidate, root_causes.get(candidate["category"]), pred, kind)
            for candidate in candidates["rows"]]
    rows = sorted(rows, key=_rank_key)[:top]
    headline, findings, evidence = _headline(rows, kind), _findings(rows), _evidence(rows)
    output = {"actions": rows, "forecast": candidates["forecast"], "policy": POLICY}
    warning = None
    if with_first_warning:
        warning = agent_run.call("first_warning", first_warning.first_warning, ctx.system, ctx.horizon, ctx.asof,
                                 summary=lambda found: found["text"])
    output["cards"] = agent_run.call("playbook_cards", cards.build_cards, ctx, rows, candidates["rows"], pred, corr,
                                     candidates["forecast"], warning,
                                     summary=lambda built: f"{len(built)} cards") or []
    return agent_run.result(NAME, ROLE, ctx, headline, findings, output, evidence)
