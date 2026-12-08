"""Evidence selection and the final report (plan sections 7 and 8).

Reads the ranking (ranking.rank output), the main incident from the evidence graph, the transformer alarm runs and
the investigation summary; returns the report: root cause, confidence, alternatives, incident, timeline, evidence
for and against, limitations, weights, transformer use, investigation summary and trace. Deterministic: every
number, time, node and line number comes from a tool result; the controller's words appear only as trace reasons.
"""
from __future__ import annotations

from app import store
from app.agents.investigation.config import CONFIG
from app.agents.investigation.tools import fmt_t

MINUTES_SHOWN_UP_TO = 120         # durations up to 2 h read better in minutes, longer ones in hours
MAX_ALTERNATIVES = 5
MAX_CONSEQUENCES = 5
TIMELINE_FOLLOWERS = 4            # same-node "came after" rows added to the timeline for the top candidate
INSUFFICIENT = "Insufficient evidence"


def _name(category: str) -> str:
    return store.SHORT_CAT.get(category, category)


def _duration(start: int, end: int) -> str:
    minutes = round(abs(end - start) / 60)
    return f"{minutes} min" if minutes < MINUTES_SHOWN_UP_TO else f"{minutes / 60:.1f} h"


def _plural(count: int, word: str) -> str:
    return f"{word}{'s' if count != 1 else ''}"


def confidence(top: dict | None, runner: dict | None, strong: list[str], cfg: dict | None = None) -> dict:
    """Confidence by the plan's table (section 7). Rule-of-thumb thresholds, not measured accuracy."""
    cfg = cfg or CONFIG
    if top is None or top["score"] < cfg["min_score"]:
        return {"level": INSUFFICIENT, "margin": None,
                "rule": f"no main incident, or the top score is below {cfg['min_score']}"}
    margin = round(top["score"] - (runner["score"] if runner else 0.0), 4)
    if top["score"] >= cfg["high_score"] and margin >= cfg["high_margin"] and not strong:
        level = "High"
    elif top["score"] >= cfg["medium_score"] and margin >= cfg["medium_margin"]:
        level = "Medium"
    else:
        level = "Low"
    return {"level": level, "margin": margin, "strong_contradictions": strong,
            "rule": (f"High: score >= {cfg['high_score']}, margin >= {cfg['high_margin']} and no strong contradiction; "
                     f"Medium: score >= {cfg['medium_score']} and margin >= {cfg['medium_margin']}; Low otherwise; "
                     f"no root cause below {cfg['min_score']}. Rule-of-thumb thresholds, not measured accuracy.")}


# ---------------------------------------------------------------- supporting evidence
def _precursor_item(top: dict, kind: str) -> dict:
    precursor = top["precursor"]
    shared = precursor["shared_nodes"]
    text = (f"Initiator of a precursor incident ({precursor['title'].lower()}) that ended {fmt_t(precursor['end'])}, "
            f"{precursor['gap_min']:.0f} min before the main incident, sharing {shared} {_plural(shared, kind)}")
    if precursor["shared_categories"]:
        text += f" and {', '.join(_name(c).lower() for c in precursor['shared_categories'])}"
    return {"kind": "precursor", "text": text, "lines": []}


def _same_node_examples(top: dict, seen: set, cfg: dict) -> list[dict]:
    """Up to max_same_node_examples "led" examples, each on a different node and with a different follower; their
    (node, category pair) keys go into `seen` so the contradicting side does not reuse them."""
    examples = []
    for example in top.get("led", []):
        key = (example["entity"], example["from"], example["to"])
        same_follower = any(e["to"] == example["to"] for e in examples)
        same_node = any(e["entity"] == example["entity"] for e in examples)
        if key in seen or same_follower or same_node:
            continue
        seen.add(key)
        examples.append(example)
        if len(examples) >= cfg["max_same_node_examples"]:
            break
    return examples


def _same_node_items(top: dict, examples: list[dict], kind: str) -> list[dict]:
    items = []
    for index, example in enumerate(examples):
        lead = ""
        if index == 0 and top["multi_nodes"]:
            lead = (f"Came first on {top['first_on']} of the {top['multi_nodes']} {kind}s that logged more than one "
                    "error category; e.g. ")
        text = (f"{lead}{example['entity']}: {_name(example['from']).lower()} {fmt_t(example['t_from'])} → "
                f"{_name(example['to']).lower()} {fmt_t(example['t_to'])}")
        items.append({"kind": "same_node", "text": text, "lines": [example["line_from"], example["line_to"]]})
    return items


def _transformer_item(top: dict, runs: list[dict] | None, cfg: dict) -> dict | None:
    """The alarm that gave the transformer component its value, or None when the component is 0 or unused."""
    component = top["components"]["transformer"]
    if not runs or not component:
        return None
    first_seen, name = top["first_seen"], top["name"].lower()
    if component == 1.0:
        lo = first_seen - cfg["transformer_before_min"] * 60
        hi = first_seen + cfg["transformer_after_min"] * 60
        run = min((r for r in runs if lo <= r["start"] <= hi), key=lambda r: abs(r["start"] - first_seen))
        relation = "before" if run["start"] <= first_seen else "after"
        return {"kind": "transformer",
                "text": f"Transformer alarm from {fmt_t(run['start'])}, {_duration(run['start'], first_seen)} {relation} "
                        f"the first {name} line (score {run['max_score']:.2f})", "lines": []}
    run = max((r for r in runs if r["start"] < first_seen), key=lambda r: r["start"])
    return {"kind": "transformer",
            "text": f"A transformer alarm was already running at the first {name} line (since {fmt_t(run['start'])})", "lines": []}


def _spread_item(top: dict, kind: str) -> dict | None:
    if not top["spread_links"]:
        return None
    return {"kind": "spread",
            "text": f"Reached {top['entities']} {_plural(top['entities'], kind)} through {top['spread_links']} "
                    "same-category links", "lines": []}


def _supporting(top: dict, runs: list[dict] | None, kind: str, seen: set, cfg: dict) -> list[dict]:
    """Up to max_supporting items: first line, precursor, one same-node example, transformer timing, spread, then
    the second same-node example."""
    items = [{"kind": "first_line", "text": f"First {top['name'].lower()} line: {top['first_entity']} at "
                                            f"{fmt_t(top['first_seen'])}", "lines": [top["first_line"]]}]
    if top.get("precursor"):
        items.append(_precursor_item(top, kind))
    examples = _same_node_items(top, _same_node_examples(top, seen, cfg), kind)
    for item in examples[:1] + [_transformer_item(top, runs, cfg), _spread_item(top, kind)] + examples[1:]:
        if item:
            items.append(item)
    return items[: cfg["max_supporting"]]


# ---------------------------------------------------------------- contradicting evidence
def _other_first_item(top: dict, seen: set, kind: str) -> dict:
    other = top["multi_nodes"] - top["first_on"]
    example = next((f for f in top.get("followed", []) if (f["entity"], f["from"], f["to"]) not in seen), None)
    text = (f"On {other} of the {top['multi_nodes']} {kind}s with more than one error category, another category "
            "came first or at the same time")
    if example:
        text += (f" (e.g. {example['entity']}: {_name(example['from']).lower()} {fmt_t(example['t_from'])} → "
                 f"{_name(example['to']).lower()} {fmt_t(example['t_to'])})")
    lines = [example["line_from"], example["line_to"]] if example else []
    return {"kind": "other_first", "text": text, "lines": lines}


def _contradicting(top: dict, ranking: dict, incident: dict, runs: list[dict] | None, kind: str, seen: set,
                   cfg: dict) -> tuple[list[dict], list[str]]:
    """Contradicting items in priority order, and the strong contradictions that rule out High confidence."""
    items, strong = [], []
    if ranking["winner_differs_without_transformer"]:
        alternative = ranking["top_without_transformer"]
        items.append({"kind": "transformer_dependence",
                      "text": f"Without the transformer component, {alternative['name'].lower()} would rank first "
                              f"({alternative['score']:.2f}). For information: the ranking and confidence use the "
                              "full score.", "lines": []})
    if incident["starts_at_region_edge"]:
        items.append({"kind": "edge",
                      "text": f"The incident still starts at the edge of the furthest data retrieved "
                              f"({fmt_t(incident['start'])}); its cause may lie earlier", "lines": []})
        strong.append("incident starts at the edge of the retrieved data")
    other = top["multi_nodes"] - top["first_on"]
    if other > 0:
        items.append(_other_first_item(top, seen, kind))
        share = other / top["multi_nodes"]
        if share >= cfg["other_first_strong"] and top["multi_nodes"] >= cfg["shrink_n"]:
            strong.append(f"another category came first on {share:.0%} of multi-category {kind}s")
    rows = ranking["ranking"]
    if len(rows) > 1 and rows[0]["score"] - rows[1]["score"] < cfg["close_runner_up"]:
        items.append({"kind": "runner_up",
                      "text": f"{rows[1]['name']} scores within {cfg['close_runner_up']} "
                              f"({rows[1]['score']:.2f} against {rows[0]['score']:.2f})", "lines": []})
    early = [r for r in runs or [] if r["start"] <= top["first_seen"] - cfg["alarm_well_before_min"] * 60]
    if early:
        run = early[-1]
        items.append({"kind": "alarm_before",
                      "text": f"Transformer alarm from {fmt_t(run['start'])}, "
                              f"{_duration(run['start'], top['first_seen'])} before the first {top['name'].lower()} "
                              "line: something may have started earlier", "lines": []})
        strong.append("transformer alarm well before the first appearance")
    return items, strong


def select_evidence(top: dict, ranking: dict, inc: dict, runs: list[dict] | None, kind: str,
                    cfg: dict | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """Supporting (up to 4) and contradicting (up to 3) items for the top candidate, plus the strong contradictions
    that rule out High confidence. One item per (node, category pair)."""
    cfg = cfg or CONFIG
    seen: set = set()
    supporting = _supporting(top, runs, kind, seen, cfg)
    contradicting, strong = _contradicting(top, ranking, inc, runs, kind, seen, cfg)
    return supporting, contradicting[: cfg["max_contradicting"]], strong


# ---------------------------------------------------------------- report
def timeline(inc: dict, top: dict | None, cfg: dict | None = None) -> list[dict]:
    """First appearance of each category (and of a precursor winner), plus the top candidate's same-node followers;
    one row per (node, category), in time order."""
    cfg = cfg or CONFIG
    rows = [{"t": c["first_seen"], "entity": c["first_entity"], "category": c["category"], "name": c["name"],
             "line": c["first_line"], "what": "first appearance"} for c in inc["categories"]]
    if top and top.get("precursor"):
        rows.append({"t": top["first_seen"], "entity": top["first_entity"], "category": top["category"],
                     "name": top["name"], "line": top["first_line"],
                     "what": f"first appearance in the precursor incident ({top['precursor']['title'].lower()})"})
    if top:
        for follower in top.get("led", [])[:TIMELINE_FOLLOWERS]:
            rows.append({"t": follower["t_to"], "entity": follower["entity"], "category": follower["to"],
                         "name": _name(follower["to"]), "line": follower["line_to"],
                         "what": f"after {_name(follower['from']).lower()} on the same node"})
    seen, ordered = set(), []
    for row in sorted(rows, key=lambda r: (r["t"], r["line"])):
        key = (row["entity"], row["category"])
        if key not in seen:
            seen.add(key)
            ordered.append(row)
    return ordered[: cfg["max_timeline"]]


def limitations(transformer_used: bool, tr_info: dict, weights: dict, inv: dict, cfg: dict | None = None) -> list[str]:
    """The facts that bound the result (plan section 8)."""
    cfg = cfg or CONFIG
    items = ["Association in time and place, not proven cause: the root cause is the error category that came first "
             "and led on the same nodes."]
    if transformer_used:
        items.append(f"Transformer scores are recorded inference from the rolling evaluation ({tr_info.get('model')}, "
                     f"{tr_info.get('horizon_min')} min horizon), not a live run, and are raw scores, not "
                     "probabilities. They exist only at sampled times (no benchmark alert in the 30 min before), so "
                     "the series has gaps around labelled incidents.")
    else:
        renormalised = ", ".join(f"{name} {weight:.2f}" for name, weight in weights.items())
        items.append("No transformer scores were recorded around this incident (they exist only for the rolling test "
                     "periods): the transformer component was dropped and the other weights renormalised ("
                     + renormalised + ").")
    items.append("Confidence levels are rule-of-thumb thresholds, not measured accuracy: these logs carry no root-cause "
                 "labels to measure them against.")
    if inv.get("step_limit_reached"):
        items.append(f"The step limit ({cfg['max_steps']}) was reached before the investigator finished.")
    if inv.get("lookback_cap_reached"):
        items.append(f"The {cfg['max_lookback_h']} h look-back cap was reached.")
    items.append("These logs have no CPU, memory, latency or software-version data.")
    return items


def _candidate_entry(row: dict) -> dict:
    """A ranked candidate as the report lists it (root cause or alternative)."""
    return {"id": row["id"], "category": row["category"], "name": row["name"], "score": row["score"],
            "score_without_transformer": row["score_without_transformer"], "components": row["components"],
            "first_seen": row["first_seen"], "first_entity": row["first_entity"], "first_line": row["first_line"],
            "precursor_incident": (row.get("precursor") or {}).get("key")}


def _incident_entry(incident: dict, top: dict | None) -> dict:
    """The main incident as the report shows it; consequences are its other categories, largest first."""
    by_size = sorted(incident["category_lines"], key=lambda c: -incident["category_lines"][c])
    consequences = [_name(c) for c in by_size if not top or c != top["category"]][:MAX_CONSEQUENCES]
    return {"key": incident["key"], "title": incident["title"], "start": incident["start"], "end": incident["end"],
            "ongoing": incident["ongoing"], "nodes": incident["entities"], "lines": incident["lines"],
            "services": incident["services"], "dependencies": incident["dependencies"],
            "locations": incident["locations"], "consequences": consequences}


def _open_questions(inv: dict, named: bool, incident: dict | None, top: dict | None, cfg: dict) -> list[str]:
    questions = list(inv.get("open_questions", []))
    if named or questions:
        return questions
    if not incident:
        return ["No significant error-level incident overlaps the latest anomaly or is active at the replay time."]
    return [f"The best candidate scores {top['score']:.2f}, below {cfg['min_score']}."]


def build(system: str, inc: dict | None, ranking: dict | None, runs: list[dict] | None, tr_info: dict, inv: dict,
          trace: list[dict], cfg: dict | None = None) -> dict:
    """The final report. `inc`: the main incident (full graph row) or None. `ranking`: ranking.rank() output."""
    cfg = cfg or CONFIG
    kind = store.ENTITY_KIND[system]
    rows = (ranking or {}).get("ranking", [])
    top = rows[0] if rows else None
    weights = (ranking or {}).get("weights") or cfg["weights"]
    transformer_used = bool(ranking and ranking["transformer_used"])
    if inc and top:
        supporting, contradicting, strong = select_evidence(top, ranking, inc, runs, kind, cfg)
    else:
        supporting, contradicting, strong = [], [], []
    level = confidence(top if inc else None, rows[1] if len(rows) > 1 else None, strong, cfg)
    named = level["level"] != INSUFFICIENT
    alternatives = rows[1:] if named else rows
    return {
        "root_cause": {**_candidate_entry(top), "confidence": level["level"]} if named else None,
        "confidence": level,
        "alternatives": [_candidate_entry(r) for r in alternatives][:MAX_ALTERNATIVES],
        "incident": _incident_entry(inc, top) if inc else None,
        "timeline": timeline(inc, top, cfg) if inc else [],
        "supporting": supporting if named else [],
        "contradicting": contradicting,
        "limitations": limitations(transformer_used, tr_info, weights, inv, cfg),
        "weights": weights,
        "transformer": {"used": transformer_used,
                        "winner_differs_without_transformer": bool(ranking and ranking["winner_differs_without_transformer"]),
                        "top_without_transformer": (ranking or {}).get("top_without_transformer"), **tr_info},
        "investigation": {**{k: v for k, v in inv.items() if k != "open_questions"},
                          "open_questions": _open_questions(inv, named, inc, top, cfg)},
        "trace": trace,
    }
