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

Two changes from the plan's brief:
1. The transformer never decides a root cause on its own: the ranking is computed with and without it, and if the
   top candidate differs the report says so and confidence is capped at Medium (report.py).
2. When no transformer scores were recorded around the incident, that component is dropped and the other three
   weights are renormalised.
"""
from __future__ import annotations

import math

from app.agents.investigation.config import CONFIG

COMPONENTS = ("precedence", "cross_node", "transformer", "support")


def shrink(share: float | None, n: int, k: int | None = None) -> float:
    """A share from n observations, pulled toward 0.5 when n < k (n = 0 gives 0.5)."""
    k = k or CONFIG["shrink_n"]
    if share is None or n <= 0:
        return 0.5
    w = min(n, k) / k
    return w * share + (1 - w) * 0.5


def transformer_component(first_seen: int, runs: list[dict], cfg: dict | None = None) -> float:
    cfg = cfg or CONFIG
    lo, hi = first_seen - cfg["transformer_before_min"] * 60, first_seen + cfg["transformer_after_min"] * 60
    if any(lo <= r["start"] <= hi for r in runs):
        return 1.0
    if any(r["start"] < lo and r["end"] > first_seen - 300 for r in runs):   # no unalarmed sample in between
        return 0.5
    return 0.0


def score_of(comp: dict, use_transformer: bool, weights: dict | None = None) -> float:
    w = {k: v for k, v in (weights or CONFIG["weights"]).items() if use_transformer or k != "transformer"}
    tot = sum(w.values())
    return sum(v * comp[k] for k, v in w.items()) / tot


def components(cands: list[dict], runs: list[dict] | None, cfg: dict | None = None) -> list[dict]:
    """Component scores per candidate. `cands`: category rows with first_seen, precedes, preceded_by, multi_nodes,
    first_on, lines, entities, spread_links. `runs`: transformer alarm runs, or None when no scores were recorded."""
    cfg = cfg or CONFIG
    if not cands:
        return []
    t0 = min(c["first_seen"] for c in cands)
    mx = {k: max(c[k] for c in cands) for k in ("lines", "entities", "spread_links")}
    out = []
    for c in cands:
        n = c["precedes"] + c["preceded_by"]
        prec = 0.5 * (c["first_seen"] == t0) + 0.5 * shrink(c["precedes"] / n if n else None, n, cfg["shrink_n"])
        cross = shrink(c["first_on"] / c["multi_nodes"] if c["multi_nodes"] else None, c["multi_nodes"], cfg["shrink_n"])
        sup = [math.log1p(c[k]) / math.log1p(mx[k]) for k in mx if mx[k] > 0]
        comp = {"precedence": round(prec, 4), "cross_node": round(cross, 4),
                "transformer": None if runs is None else transformer_component(c["first_seen"], runs, cfg),
                "support": round(sum(sup) / len(sup), 4) if sup else 0.0}
        out.append({**c, "components": comp})
    return out


def rank(cands: list[dict], runs: list[dict] | None, cfg: dict | None = None) -> dict:
    """Rank candidates with and without the transformer component.

    Returns the ranking (with the transformer when scores were recorded), the ranking without it, whether the top
    candidate depends on the transformer, and the weights actually used."""
    cfg = cfg or CONFIG
    rows = components(cands, runs, cfg)
    used = runs is not None
    for r in rows:
        r["score"] = round(score_of(r["components"], used, cfg["weights"]), 4)
        r["score_without_transformer"] = round(score_of(r["components"], False, cfg["weights"]), 4)
    key = lambda s: (lambda r: (-r[s], r["first_seen"], r["category"]))  # noqa: E731  (ties: earlier first)
    ranking = sorted(rows, key=key("score"))
    without = sorted(rows, key=key("score_without_transformer"))
    w = {k: v for k, v in cfg["weights"].items() if used or k != "transformer"}
    tot = sum(w.values())
    return {"ranking": ranking, "without_transformer": [r["category"] for r in without],
            "transformer_used": used,
            "depends_on_transformer": bool(used and ranking and ranking[0]["category"] != without[0]["category"]),
            "top_without_transformer": ({"category": without[0]["category"], "name": without[0].get("name"),
                                         "score": without[0]["score_without_transformer"]} if without else None),
            "weights": {k: round(v / tot, 4) for k, v in w.items()}}
