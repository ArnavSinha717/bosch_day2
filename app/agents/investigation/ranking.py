"""Deterministic root-cause ranking (plan section 6).

    score = 0.35 precedence + 0.25 cross-node consistency + 0.20 transformer + 0.20 support

The weights live in CONFIG["weights"] (config.py). Every component is in [0, 1]:

precedence   0.5 if the category appeared first in the incident, plus 0.5 x its share of "came before" among its
             same-node precedence links; with fewer than 5 links the share is shrunk toward 0.5
cross_node   its share of "came first" on nodes with 2+ error categories that logged it (shrunk the same way)
transformer  1 if a transformer alarm began 15 min before to 60 min after the category's first appearance,
             0.5 if an alarm was already running then (its last alarmed sample is less than 5 min before), 0 if none
support      mean of log-scaled lines, nodes reached and same-category spread links, each relative to the
             largest candidate (a term is skipped when every candidate has 0)

Candidates are the main incident's categories plus the initiators of precursor incidents (graph.py). A candidate
carries `first_in_incident` (precursor initiators came before the whole main incident, so they count as first) and
an `id` (a precursor's category can also occur inside the main incident).

The plan's score decides the ranking. It is also computed without the transformer component, only to report when
the winner would differ (report.py adds one contradicting item; ranking and confidence are unchanged). When no
transformer scores were recorded around the incident, that component is dropped and the other three weights are
renormalised.

Reads candidate rows and transformer alarm runs (no store access); rank() returns the ranked rows with their
components and scores, the ranking without the transformer and the weights used.
"""
from __future__ import annotations

import math

from app.agents.investigation.config import CONFIG

# Transformer samples are 5 min apart: a run whose last alarmed sample is less than one sample before the first
# appearance had no unalarmed sample in between, so it was still running.
ALARM_STILL_RUNNING_S = 300

SUPPORT_TERMS = ("lines", "entities", "spread_links")


def shrink(share: float | None, observations: int, enough: int | None = None) -> float:
    """A share from `observations` observations, pulled toward 0.5 when there are fewer than `enough` (0 gives 0.5)."""
    enough = enough or CONFIG["shrink_n"]
    if share is None or observations <= 0:
        return 0.5
    weight = min(observations, enough) / enough
    return weight * share + (1 - weight) * 0.5


def transformer_component(first_seen: int, runs: list[dict], cfg: dict | None = None) -> float:
    """1.0 if an alarm run began around the first appearance, 0.5 if one was still running then, else 0.0."""
    cfg = cfg or CONFIG
    lo = first_seen - cfg["transformer_before_min"] * 60
    hi = first_seen + cfg["transformer_after_min"] * 60
    if any(lo <= run["start"] <= hi for run in runs):
        return 1.0
    if any(run["start"] < lo and run["end"] > first_seen - ALARM_STILL_RUNNING_S for run in runs):
        return 0.5
    return 0.0


def _weights_used(weights: dict, use_transformer: bool) -> dict:
    """The weights, without the transformer's when its component is not used."""
    return {name: weight for name, weight in weights.items() if use_transformer or name != "transformer"}


def score_of(comp: dict, use_transformer: bool, weights: dict | None = None) -> float:
    """The weighted mean of a candidate's components, with or without the transformer component."""
    used = _weights_used(weights or CONFIG["weights"], use_transformer)
    total = sum(used.values())
    return sum(weight * comp[name] for name, weight in used.items()) / total


def _support(candidate: dict, largest: dict) -> float:
    """Mean of the log-scaled support terms, each relative to the largest candidate (terms all at 0 are skipped)."""
    terms = [math.log1p(candidate[name]) / math.log1p(largest[name]) for name in largest if largest[name] > 0]
    return round(sum(terms) / len(terms), 4) if terms else 0.0


def _component_scores(candidate: dict, earliest: int, largest: dict, runs: list[dict] | None, cfg: dict) -> dict:
    """The four components of one candidate."""
    links = candidate["precedes"] + candidate["preceded_by"]
    if "first_in_incident" in candidate:
        first = candidate["first_in_incident"]
    else:
        first = candidate["first_seen"] == earliest
    came_before_share = candidate["precedes"] / links if links else None
    precedence = 0.5 * first + 0.5 * shrink(came_before_share, links, cfg["shrink_n"])
    multi_nodes = candidate["multi_nodes"]
    came_first_share = candidate["first_on"] / multi_nodes if multi_nodes else None
    cross_node = shrink(came_first_share, multi_nodes, cfg["shrink_n"])
    transformer = None if runs is None else transformer_component(candidate["first_seen"], runs, cfg)
    return {"precedence": round(precedence, 4), "cross_node": round(cross_node, 4),
            "transformer": transformer, "support": _support(candidate, largest)}


def components(candidates: list[dict], runs: list[dict] | None, cfg: dict | None = None) -> list[dict]:
    """Component scores per candidate. `candidates`: category rows with first_seen, precedes, preceded_by, multi_nodes,
    first_on, lines, entities, spread_links. `runs`: transformer alarm runs, or None when no scores were recorded."""
    cfg = cfg or CONFIG
    if not candidates:
        return []
    earliest = min(candidate["first_seen"] for candidate in candidates)
    largest = {name: max(candidate[name] for candidate in candidates) for name in SUPPORT_TERMS}
    return [{**candidate, "components": _component_scores(candidate, earliest, largest, runs, cfg)}
            for candidate in candidates]


def _sorted_by(rows: list[dict], score_field: str) -> list[dict]:
    """The rows by descending score; ties go to the earlier first appearance, then to the id."""
    def order(row: dict) -> tuple:
        return -row[score_field], row["first_seen"], row["id"]
    return sorted(rows, key=order)


def _top_row(row: dict) -> dict:
    """The winner of the ranking without the transformer, as reported."""
    return {"id": row["id"], "category": row["category"], "name": row.get("name"),
            "score": row["score_without_transformer"]}


def rank(candidates: list[dict], runs: list[dict] | None, cfg: dict | None = None) -> dict:
    """Rank candidates with and without the transformer component.

    Returns the ranking (with the transformer when scores were recorded), the ranking without it, whether the top
    candidate would differ without the transformer, and the weights actually used."""
    cfg = cfg or CONFIG
    rows = components(candidates, runs, cfg)
    used = runs is not None
    for row in rows:
        row["score"] = round(score_of(row["components"], used, cfg["weights"]), 4)
        row["score_without_transformer"] = round(score_of(row["components"], False, cfg["weights"]), 4)
        row.setdefault("id", row["category"])
    ranking = _sorted_by(rows, "score")
    without = _sorted_by(rows, "score_without_transformer")
    weights = _weights_used(cfg["weights"], used)
    total = sum(weights.values())
    return {"ranking": ranking, "without_transformer": [row["id"] for row in without],
            "transformer_used": used,
            "winner_differs_without_transformer": bool(used and ranking and ranking[0]["id"] != without[0]["id"]),
            "top_without_transformer": _top_row(without[0]) if without else None,
            "weights": {name: round(weight / total, 4) for name, weight in weights.items()}}
