"""Evidence selection and the final report (plan sections 7 and 8). Deterministic: every number, time, node and
line number comes from a tool result; the controller's words appear only as the reasons in the trace."""
from __future__ import annotations

from app import store
from app.agents.investigation.config import CONFIG
from app.agents.investigation.tools import fmt_t

LEVELS = ("High", "Medium", "Low")


def _name(c: str) -> str:
    return store.SHORT_CAT.get(c, c)


def _mins(a: int, b: int) -> str:
    m = round(abs(b - a) / 60)
    return f"{m} min" if m < 120 else f"{m / 60:.1f} h"


def confidence(top: dict | None, runner: dict | None, strong: list[str], depends: bool, cfg: dict | None = None) -> dict:
    """Rule-of-thumb confidence (not measured accuracy)."""
    cfg = cfg or CONFIG
    if top is None or top["score"] < cfg["min_score"]:
        return {"level": "Insufficient evidence", "margin": None,
                "rule": f"no main incident, or the top score is below {cfg['min_score']}"}
    margin = round(top["score"] - (runner["score"] if runner else 0.0), 4)
    if top["score"] >= cfg["high_score"] and margin >= cfg["high_margin"] and not strong:
        level = "High"
    elif top["score"] >= cfg["medium_score"] and margin >= cfg["medium_margin"]:
        level = "Medium"
    else:
        level = "Low"
    capped = depends and level == "High"
    if capped:
        level = "Medium"
    return {"level": level, "margin": margin, "capped_by_transformer": capped, "strong_contradictions": strong,
            "rule": (f"High: score >= {cfg['high_score']}, margin >= {cfg['high_margin']} and no strong contradiction; "
                     f"Medium: score >= {cfg['medium_score']} and margin >= {cfg['medium_margin']}; Low otherwise; "
                     f"no root cause below {cfg['min_score']}. Capped at Medium when the top candidate depends on the "
                     "transformer. Rule-of-thumb thresholds, not measured accuracy.")}


def select_evidence(top: dict, ranking: dict, inc: dict, runs: list[dict] | None, kind: str, cfg: dict | None = None):
    """Supporting (up to 4) and contradicting (up to 3) items for the top candidate, plus the strong contradictions
    that rule out High confidence. One item per (node, category pair)."""
    cfg = cfg or CONFIG
    name = top["name"]
    sup, con, strong, seen = [], [], [], set()
    rows = ranking["ranking"]
    # ---- supporting
    sup.append({"kind": "first_line", "text": f"First {name.lower()} line: {top['first_entity']} at {fmt_t(top['first_seen'])}",
                "lines": [top["first_line"]]})
    ex = []
    for x in top.get("led", []):
        k = (x["entity"], x["from"], x["to"])
        if k in seen or any(e["to"] == x["to"] for e in ex) or any(e["entity"] == x["entity"] for e in ex):
            continue
        seen.add(k)
        ex.append(x)
        if len(ex) >= cfg["max_same_node_examples"]:
            break
    ex_items = []
    for j, x in enumerate(ex):
        lead = (f"Came first on {top['first_on']} of the {top['multi_nodes']} {kind}s that logged more than one error "
                "category; e.g. " if j == 0 and top["multi_nodes"] else "")
        ex_items.append({"kind": "same_node", "text": f"{lead}{x['entity']}: {_name(x['from']).lower()} {fmt_t(x['t_from'])} → "
                                                     f"{_name(x['to']).lower()} {fmt_t(x['t_to'])}",
                         "lines": [x["line_from"], x["line_to"]]})
    tr_item = None
    tc = top["components"]["transformer"]
    if runs and tc:
        fs = top["first_seen"]
        lo, hi = fs - cfg["transformer_before_min"] * 60, fs + cfg["transformer_after_min"] * 60
        if tc == 1.0:
            r = min((r for r in runs if lo <= r["start"] <= hi), key=lambda r: abs(r["start"] - fs))
            rel = "before" if r["start"] <= fs else "after"
            tr_item = {"kind": "transformer", "text": f"Transformer alarm from {fmt_t(r['start'])}, {_mins(r['start'], fs)} "
                                                      f"{rel} the first {name.lower()} line (score {r['max_score']:.2f})",
                       "lines": []}
        else:
            r = max((r for r in runs if r["start"] < fs), key=lambda r: r["start"])
            tr_item = {"kind": "transformer", "text": f"A transformer alarm was already running at the first {name.lower()} "
                                                      f"line (since {fmt_t(r['start'])})", "lines": []}
    spread = ({"kind": "spread", "text": f"Reached {top['entities']} {kind}{'s' if top['entities'] != 1 else ''} through "
                                         f"{top['spread_links']} same-category links", "lines": []}
              if top["spread_links"] else None)
    for it in ex_items[:1] + [tr_item, spread] + ex_items[1:]:
        if it:
            sup.append(it)
    sup = sup[: cfg["max_supporting"]]
    # ---- contradicting, in priority order
    if ranking["depends_on_transformer"]:
        alt = ranking["top_without_transformer"]
        con.append({"kind": "transformer_dependence",
                    "text": f"The ranking depends on the transformer signal: without it, {alt['name'].lower()} would rank "
                            f"first ({alt['score']:.2f}). Confidence is capped at Medium.", "lines": []})
    if inc["starts_at_region_edge"]:
        con.append({"kind": "edge", "text": f"The incident still starts at the edge of the furthest data retrieved "
                                            f"({fmt_t(inc['start'])}); its cause may lie earlier", "lines": []})
        strong.append("incident starts at the edge of the retrieved data")
    other = top["multi_nodes"] - top["first_on"]
    if other > 0:
        x = next((f for f in top.get("followed", []) if (f["entity"], f["from"], f["to"]) not in seen), None)
        share = other / top["multi_nodes"]
        con.append({"kind": "other_first",
                    "text": f"On {other} of the {top['multi_nodes']} {kind}s with more than one error category, another "
                            "category came first or at the same time"
                            + (f" (e.g. {x['entity']}: {_name(x['from']).lower()} {fmt_t(x['t_from'])} → "
                               f"{_name(x['to']).lower()} {fmt_t(x['t_to'])})" if x else ""),
                    "lines": [x["line_from"], x["line_to"]] if x else []})
        if share >= cfg["other_first_strong"] and top["multi_nodes"] >= cfg["shrink_n"]:
            strong.append(f"another category came first on {share:.0%} of multi-category {kind}s")
    if len(rows) > 1 and rows[0]["score"] - rows[1]["score"] < cfg["close_runner_up"]:
        con.append({"kind": "runner_up", "text": f"{rows[1]['name']} scores within {cfg['close_runner_up']} "
                                                 f"({rows[1]['score']:.2f} against {rows[0]['score']:.2f})", "lines": []})
    if runs:
        early = [r for r in runs if r["start"] <= top["first_seen"] - cfg["alarm_well_before_min"] * 60]
        if early:
            r = early[-1]
            con.append({"kind": "alarm_before", "text": f"Transformer alarm from {fmt_t(r['start'])}, "
                                                        f"{_mins(r['start'], top['first_seen'])} before the first "
                                                        f"{name.lower()} line: something may have started earlier",
                        "lines": []})
            strong.append("transformer alarm well before the first appearance")
    if len(rows) == 1:
        con.append({"kind": "single_category", "text": "Only one error category in the incident: there is no competing "
                                                       "category to compare against", "lines": []})
        strong.append("single category")
    return sup, con[: cfg["max_contradicting"]], strong


def timeline(inc: dict, top: dict | None, cfg: dict | None = None) -> list[dict]:
    cfg = cfg or CONFIG
    rows = [{"t": c["first_seen"], "entity": c["first_entity"], "category": c["category"], "name": c["name"],
             "line": c["first_line"], "what": "first appearance"} for c in inc["categories"]]
    if top:
        for x in top.get("led", [])[:4]:
            rows.append({"t": x["t_to"], "entity": x["entity"], "category": x["to"], "name": _name(x["to"]),
                         "line": x["line_to"], "what": f"after {_name(x['from']).lower()} on the same node"})
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r["t"], r["line"])):
        k = (r["entity"], r["category"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out[: cfg["max_timeline"]]


def limitations(transformer_used: bool, tr_info: dict, weights: dict, inv: dict, cfg: dict | None = None) -> list[str]:
    cfg = cfg or CONFIG
    out = ["Association in time and place, not proven cause: the root cause is the error category that came first "
           "and led on the same nodes."]
    if transformer_used:
        out.append(f"Transformer scores are recorded inference from the rolling evaluation ({tr_info.get('model')}, "
                   f"{tr_info.get('horizon_min')} min horizon), not a live run, and are raw scores, not probabilities. "
                   "They exist only at sampled times (no benchmark alert in the 30 min before), so the series has gaps "
                   "around labelled incidents.")
    else:
        out.append("No transformer scores were recorded around this incident (they exist only for the rolling test "
                   "periods): the transformer component was dropped and the other weights renormalised ("
                   + ", ".join(f"{k} {v:.2f}" for k, v in weights.items()) + ").")
    out.append("Confidence levels are rule-of-thumb thresholds, not measured accuracy: these logs carry no root-cause "
               "labels to measure them against.")
    if inv.get("step_limit_reached"):
        out.append(f"The step limit ({cfg['max_steps']}) was reached before the investigator finished.")
    if inv.get("lookback_cap_reached"):
        out.append(f"The {cfg['max_lookback_h']} h look-back cap was reached.")
    out.append("These logs have no CPU, memory, latency or software-version data.")
    return out


def build(system: str, inc: dict | None, ranking: dict | None, runs: list[dict] | None, tr_info: dict, inv: dict,
          trace: list[dict], cfg: dict | None = None) -> dict:
    """The final report. `inc`: the main incident (full graph row) or None. `ranking`: ranking.rank() output."""
    cfg = cfg or CONFIG
    kind = store.ENTITY_KIND[system]
    rows = (ranking or {}).get("ranking", [])
    top = rows[0] if rows else None
    weights = (ranking or {}).get("weights") or cfg["weights"]
    used = bool(ranking and ranking["transformer_used"])
    sup, con, strong = (select_evidence(top, ranking, inc, runs, kind, cfg) if inc and top else ([], [], []))
    conf = confidence(top if inc else None, rows[1] if len(rows) > 1 else None, strong,
                      bool(ranking and ranking["depends_on_transformer"]), cfg)
    named = conf["level"] != "Insufficient evidence"
    alt = lambda r: {"category": r["category"], "name": r["name"], "score": r["score"],  # noqa: E731
                     "score_without_transformer": r["score_without_transformer"], "components": r["components"],
                     "first_seen": r["first_seen"], "first_entity": r["first_entity"], "first_line": r["first_line"]}
    questions = list(inv.get("open_questions", []))
    if not named:
        questions = questions or (["No significant error-level incident overlaps the latest anomaly or is active at the "
                                   "replay time."] if not inc else
                                  [f"The best candidate scores {top['score']:.2f}, below {cfg['min_score']}."])
    report = {
        "root_cause": ({**alt(top), "confidence": conf["level"]} if named else None),
        "confidence": conf,
        "alternatives": [alt(r) for r in (rows[1:] if named else rows)][:5],
        "incident": ({"key": inc["key"], "title": inc["title"], "start": inc["start"], "end": inc["end"],
                      "ongoing": inc["ongoing"], "nodes": inc["entities"], "lines": inc["lines"],
                      "services": inc["services"], "dependencies": inc["dependencies"],
                      "consequences": [_name(c) for c in sorted(inc["category_lines"], key=lambda c: -inc["category_lines"][c])
                                       if not top or c != top["category"]][:5]} if inc else None),
        "timeline": timeline(inc, top, cfg) if inc else [],
        "supporting": sup if named else [],
        "contradicting": con,
        "limitations": limitations(used, tr_info, weights, inv, cfg),
        "weights": weights,
        "transformer": {"used": used, "depends_on_transformer": bool(ranking and ranking["depends_on_transformer"]),
                        "top_without_transformer": (ranking or {}).get("top_without_transformer"), **tr_info},
        "investigation": {**{k: v for k, v in inv.items() if k != "open_questions"}, "open_questions": questions},
        "trace": trace,
    }
    return report
