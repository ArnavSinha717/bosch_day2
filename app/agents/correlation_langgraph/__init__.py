"""Correlation Agent: finds the incident behind an anomaly and names its most likely cause.

LangGraph graph:

    START -> retrieve -> build_graph --(main incident starts at the window edge?)--> retrieve   (look further back)
                                     \\--(otherwise)--> rank -> verdict -> END

retrieve     get_historical_data: the 2 h before the replay time (or the marked region); every look-back doubles
             the window, up to 100 h
build_graph  build_evidence_graph (C3 incidents, who came first where) + transformer_inference (anomaly scores)
rank         deterministic weighted score per error category of the main incident
verdict      an LLM (Gemini) reads the ranking, the top incidents and the anomaly scores and names the cause;
             without GEMINI_API_KEY (or with LP2_CORR_LLM=off) the top-ranked candidate is the verdict
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import store
from app.agents import gemini
from app.agents.base import Ctx, Run
from app.agents.correlation import tools

NAME = "Correlation Agent"
ROLE = ("Finds the incident behind an anomaly: groups related errors across nodes into an evidence graph, looks "
        "further back when needed (up to 100 h), ranks the candidate causes and gives a verdict")
TOOLS = ["get_historical_data", "build_evidence_graph", "transformer_inference"]
START_H, MAX_LOOKBACKS = 2, 6
WEIGHTS = {"first": 0.35, "precedence": 0.30, "cross_node": 0.20, "reach": 0.15}


class State(TypedDict, total=False):
    ctx: dict
    start: int            # start of the current window (the window always ends at asof)
    lookbacks: int
    history: list         # get_historical_data results, one per window
    graph: dict           # latest evidence graph
    transformer: dict     # latest transformer_inference result
    ranking: list
    verdict: dict


# ------------------------------------------------------------------ nodes
def retrieve(state: State, config) -> dict:
    ctx, R = state["ctx"], config["configurable"]["run"]
    asof = ctx["asof"]
    if "start" not in state:
        start, n = ctx["start"] or asof - START_H * 3600, 0
    else:
        start, n = asof - min(2 * (asof - state["start"]), tools.MAX_LOOKBACK_H * 3600), state["lookbacks"] + 1
    D = R.call("get_historical_data", tools.get_historical_data, ctx["system"], start=start, end=asof, asof=asof,
               summary=lambda d: f"{d['hours']:g} h: {d['error_lines']:,} error lines, {d['groups']} groups on {d['nodes']} nodes")
    return {"start": D["start"], "lookbacks": n, "history": state.get("history", []) + [D]}


def build_graph(state: State, config) -> dict:
    ctx, R = state["ctx"], config["configurable"]["run"]
    span = dict(start=state["start"], end=ctx["asof"], asof=ctx["asof"])
    G = R.call("build_evidence_graph", tools.build_evidence_graph, ctx["system"], **span,
               summary=lambda g: f"{len(g['incidents'])} incident(s)" + (
                   f"; main: {g['incidents'][0]['title']} on {g['incidents'][0]['entities']} nodes"
                   + (" (starts at the window edge)" if g["incidents"][0]["starts_at_edge"] else "") if g["incidents"] else ""))
    T = R.call("transformer_inference", tools.transformer_inference, ctx["system"], **span, horizon=ctx["horizon"],
               summary=lambda t: f"{t['samples']} samples, {len(t['alarm_runs'])} alarm run(s), max score {t.get('max_score')}")
    return {"graph": G or {"incidents": [], "groups": 0}, "transformer": T or {}}


def look_further_back(state: State) -> str:
    """Retrieve more data while the main incident starts at the edge of the window (up to 100 h, 6 look-backs)."""
    incs = state["graph"]["incidents"]
    span_h = (state["ctx"]["asof"] - state["start"]) / 3600
    can = span_h < tools.MAX_LOOKBACK_H and state["lookbacks"] < MAX_LOOKBACKS \
        and state["start"] > store.data_range(state["ctx"]["system"])[0]
    return "retrieve" if incs and incs[0]["starts_at_edge"] and can else "rank"


def rank(state: State, config) -> dict:
    """score = 0.35 first + 0.30 precedence + 0.20 cross-node + 0.15 reach, per error category of the main incident."""
    incs = state["graph"]["incidents"]
    if not incs:
        return {"ranking": []}
    cats = incs[0]["evidence"]
    t0, most = min(c["first_seen"] for c in cats), max(c["entities"] for c in cats)
    rows = []
    for c in cats:
        links, x = c["precedes"] + c["preceded_by"], c["cross_node"]
        parts = {"first": max(0.0, 1 - (c["first_seen"] - t0) / 3600),        # appeared first (fades over 1 h)
                 "precedence": c["precedes"] / links if links else 0.5,       # came before other errors on the same node
                 "cross_node": x["share"] if x["share"] is not None else 0.5,  # first on nodes with several error types
                 "reach": c["entities"] / most}                                # nodes it reached
        rows.append({k: c[k] for k in ("category", "name", "first_seen", "first_entity", "first_line")}
                    | {"parts": {k: round(v, 2) for k, v in parts.items()},
                       "score": round(sum(WEIGHTS[k] * v for k, v in parts.items()), 3)})
    return {"ranking": sorted(rows, key=lambda r: -r["score"])}


JUDGE = """You are the root-cause judge of a log correlation agent. You get the ranked candidate causes (a deterministic
score and its parts), the top incidents of the evidence graph (which error appeared first where, how often it came
before other errors on the same node, how far it spread) and the transformer's anomaly scores (not probabilities).
Pick the most likely cause among the candidates, or "insufficient" if the evidence is too weak. Use only these facts.
Answer JSON: {"cause": "<candidate category or insufficient>", "confidence": "High|Medium|Low", "reason": "<two sentences citing the numbers>"}"""


def _llm_verdict(facts: dict, cats: set) -> dict:
    out = json.loads(gemini.text_of(gemini.Gemini().generate(
        [{"role": "user", "parts": [{"text": json.dumps(facts, default=str)}]}], system=JUDGE, json_mode=True)))
    if out.get("cause") not in cats | {"insufficient"} or out.get("confidence") not in ("High", "Medium", "Low"):
        raise ValueError(f"invalid verdict {out}")
    return out


def verdict(state: State, config) -> dict:
    R, rows = config["configurable"]["run"], state["ranking"]
    if not rows:
        return {"verdict": {"cause": None, "confidence": "Insufficient", "by": "rule",
                            "reason": "No significant incident (5+ nodes or 50+ error lines) in the data examined."}}
    top, gap = rows[0], rows[0]["score"] - (rows[1]["score"] if len(rows) > 1 else 0)
    v = {"cause": top["category"], "by": "rule",
         "confidence": "High" if top["score"] >= 0.7 and gap >= 0.15 else "Medium" if top["score"] >= 0.5 and gap >= 0.05 else "Low",
         "reason": f"{top['name']} ranks first ({top['score']:.2f}, {gap:.2f} ahead): it appeared first on "
                   f"{top['first_entity']} and came before other errors on the same node."}
    if gemini.available() and os.environ.get("LP2_CORR_LLM", "").lower() != "off":
        incs = [{k: i[k] for k in ("title", "start", "end", "entities", "lines", "evidence", "precedence")}
                for i in state["graph"]["incidents"]]
        facts = {"ranking": rows[:5], "incidents": incs, "transformer": state["transformer"], "history": state["history"]}
        llm = R.call("llm_verdict", _llm_verdict, facts, {r["category"] for r in rows},
                     summary=lambda o: f"{o['cause']} ({o['confidence']})")
        if llm:
            v = {**llm, "cause": None if llm["cause"] == "insufficient" else llm["cause"], "by": "gemini"}
    v["name"] = store.SHORT_CAT.get(v["cause"], v["cause"]) if v["cause"] else None
    return {"verdict": v}


@lru_cache(maxsize=1)
def graph():
    g = StateGraph(State)
    for name, fn in (("retrieve", retrieve), ("build_graph", build_graph), ("rank", rank), ("verdict", verdict)):
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "build_graph")
    g.add_conditional_edges("build_graph", look_further_back, {"retrieve": "retrieve", "rank": "rank"})
    g.add_edge("rank", "verdict")
    g.add_edge("verdict", END)
    return g.compile()


# ------------------------------------------------------------------ agent entry point
def run(ctx: Ctx, upstream: dict | None = None) -> dict:
    R = Run("correlation")
    S = graph().invoke({"ctx": ctx.as_dict()}, config={"configurable": {"run": R}})
    v, incs = S["verdict"], S["graph"]["incidents"]
    kind = store.ENTITY_KIND[ctx.system]
    for k, i in enumerate(incs):     # root cause per incident (read by the Prediction and Recommendation agents)
        ini = i["initiator"]
        i["root_cause"] = ({"category": v["cause"], "name": v["name"], "confidence": v["confidence"], "why": [v["reason"]]}
                           if k == 0 else {"category": ini["category"], "name": ini["name"], "why": [i["reason"]]})
        if k == 0 and v["cause"] is None:
            i["root_cause"] = None
    if not incs:
        headline = "No error-level incident in the data examined"
    elif v["cause"]:
        headline = f"{incs[0]['title']} on {incs[0]['entities']:,} {kind}s: {v['name'].lower()} is the likely cause ({v['confidence'].lower()} confidence)"
    else:
        headline = f"{incs[0]['title']}: insufficient evidence to name a cause"
    findings = [v["reason"]]
    if S["ranking"]:
        findings.append("Ranking: " + ", ".join(f"{r['name']} {r['score']:.2f}" for r in S["ranking"][:4]))
    findings.append(f"Looked at {(ctx.asof - S['start']) / 3600:g} h of data ({S['lookbacks']} look-back(s)); verdict by {v['by']}")
    output = {"window": [S["start"], ctx.asof], "incidents": incs, "ranking": S["ranking"], "verdict": v,
              "transformer": S["transformer"], "history": S["history"], "groups_total": S["graph"]["groups"], "triggers": []}
    evidence = [{"kind": "line", "id": r["first_line"], "label": f"first {r['name'].lower()} line, on {r['first_entity']}"}
                for r in S["ranking"][:3] if r["first_line"] is not None]
    return R.result(NAME, ROLE, ctx, headline, findings, output, evidence)
