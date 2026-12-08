"""The correlation investigation as a LangGraph graph (plan sections 2 and 3).

    START -> intake -> investigator --tool calls--> tools -> investigator ...
                                   --finish / step limit / nothing new--> ranking -> evidence -> END

intake        reads the 2 h before the replay time (or the marked region): region R1
investigator  asks the controller (rule controller; an LLM later) for the next step from a compact view of the
              state; stops at the step limit or after two steps that added nothing
tools         runs the requested tools through the cache and time fence, merges overlapping regions
ranking       deterministic root-cause ranking of the main incident's categories (ranking.py)
evidence      deterministic evidence selection and the final report (report.py)

The toolbox, controller and config travel in the run config, so one compiled graph serves every run.
"""
from __future__ import annotations

import copy
import operator
import time
from functools import lru_cache
from typing import Annotated, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from app.agents.investigation import ranking as RK
from app.agents.investigation import report as RP
from app.agents.investigation.config import CONFIG
from app.agents.investigation.controller import RuleController, finish, uncovered
from app.agents.investigation.tools import BIN, TOOLS, Toolbox, alarm_runs, fmt_t, span_text


class InvestigationState(TypedDict, total=False):
    ctx: dict              # system, asof, horizon, start (marked region), max_lookback_h, max_steps
    regions: dict          # region id -> {start, end, summary fields}; full data stays in the tool cache
    anomalies: list        # anomaly points found so far (detector, time, strength)
    transformer: dict      # "start-end" -> transformer summary
    graphs: dict           # region id -> evidence-graph summary
    candidates: list       # current root-cause candidates of the main incident
    questions: list        # open questions
    step: int              # investigator steps taken (tool-calling steps; repeats count)
    decision: dict         # the investigator's last decision
    trace: Annotated[list, operator.add]
    ranking: list          # filled by the ranking node
    ranking_info: dict
    report: dict           # filled by the evidence node
    main_region: str
    seen: list             # cache keys called in this run (repeats are served from cache and marked)
    idle: int              # consecutive steps that added nothing new
    stop: dict             # why the investigation stopped


def _conf(config) -> tuple[Toolbox, object, dict]:
    c = config["configurable"]
    return c["toolbox"], c["controller"], c.get("cfg") or CONFIG


def _row(step: int, who: str, reason: str, tool: str, args: dict, summary: str, ms: float = 0.0, cached: bool = False,
         repeat: bool = False, status: str = "ok") -> dict:
    """One trace row. Also carries the original agents' trace fields (agent, tool, args, result, status, ms)."""
    return {"step": step, "decided_by": who, "reason": reason, "tool": tool, "args": args, "summary": summary,
            "ms": ms, "cached": cached, "repeat": repeat, "status": status, "agent": "correlation", "result": summary}


# ---------------------------------------------------------------- summaries as text (trace) and view (controller)
def _region_text(rid: str, s: dict, kind: str = "node") -> str:
    return (f"{rid} {span_text(s['start'], s['end'])} ({s['hours']:g} h): {s['lines']:,} lines, {s['error_lines']:,} "
            f"error-like, {s['error_like_streams']:,} error streams on {s['nodes']:,} {kind}s; {len(s['anomalies'])} anomaly "
            f"point{'s' if len(s['anomalies']) != 1 else ''}; quiet lead-in: {'yes' if s['quiet_lead_in'] else 'no'}")


def _graph_text(rid: str, s: dict, kind: str = "node") -> str:
    m = next((i for i in s["incidents"] if i["main"]), None)
    if not m:
        return f"{rid}: {s['groups']} groups, {s['significant_incidents']} significant; no main incident"
    ini = m["initiators"][0] if m["initiators"] else None
    return (f"{rid}: {s['significant_incidents']} significant incidents; main: {m['title'].lower()} from {fmt_t(m['start'])}"
            + (", at the region edge" if m["starts_at_region_edge"] else "")
            + (f"; first: {ini['name'].lower()} on {ini['first_node']} {fmt_t(ini['first_seen'])}, first on "
               f"{ini['first_on_nodes']}/{ini['multi_type_nodes']} multi-category {kind}s" if ini else ""))


def _tr_text(s: dict) -> str:
    if not s["available"]:
        return f"{span_text(s['start'], s['end'])}: no recorded scores ({s.get('why_missing', '')})"
    runs = s["alarm_runs"]
    return (f"{span_text(s['start'], s['end'])}: {s['samples']} samples, {s['alarm_runs_total']} alarm run"
            f"{'s' if s['alarm_runs_total'] != 1 else ''}"
            + (f" (latest from {fmt_t(runs[-1]['start'])})" if runs else "")
            + f", max score {s['max_score']:.2f} at {fmt_t(s['max_t'])}")


def view(state: dict, tb: Toolbox, cfg: dict) -> dict:
    """The compact state a controller sees: counts, categories, times and line numbers, never raw log text."""
    return {"system": tb.system, "replay_time": tb.asof, "lookback_cap": tb.cap, "step": state["step"] + 1,
            "max_steps": cfg["max_steps"], "main_region": state["main_region"],
            "regions": copy.deepcopy(state["regions"]), "graphs": copy.deepcopy(state["graphs"]),
            "transformer": [copy.deepcopy(v) for v in state["transformer"].values()],
            "anomalies": list(state.get("anomalies", [])), "candidates": list(state.get("candidates", [])),
            "questions": list(state.get("questions", [])), "tools": list(TOOLS)}


def _merge_region(regions: dict, main: str, lo: int, hi: int) -> tuple[str, list[int], bool, list[str]]:
    """Merge [lo, hi] with every region it overlaps or touches. Returns (id, span, changed, absorbed ids)."""
    hit = [k for k, r in regions.items() if lo <= r["end"] + BIN and hi >= r["start"] - BIN]
    if not hit:
        return f"R{len(regions) + 1}", [lo, hi], True, []
    rid = main if main in hit else sorted(hit)[0]
    a = min([lo] + [regions[k]["start"] for k in hit])
    b = max([hi] + [regions[k]["end"] for k in hit])
    changed = [a, b] != [regions[rid]["start"], regions[rid]["end"]] or len(hit) > 1
    return rid, [a, b], changed, [k for k in hit if k != rid]


def _anomalies(regions: dict) -> list[dict]:
    pts = {(p["detector"], p["t"]): p for r in regions.values() for p in r.get("anomalies", [])}
    return sorted(pts.values(), key=lambda p: p["t"])[-24:]


def _candidates(graphs: dict, main: str) -> list[dict]:
    g = graphs.get(main)
    m = next((i for i in (g or {}).get("incidents", []) if i["main"]), None)
    return [] if not m else [{"incident": m["key"], **c} for c in m["initiators"]]


def _questions(state: dict) -> list[str]:
    R = state["regions"][state["main_region"]]
    g = state["graphs"].get(state["main_region"])
    m = next((i for i in (g or {}).get("incidents", []) if i["main"]), None)
    q = []
    if m and m["starts_at_region_edge"]:
        q.append(f"Did the main incident start before {fmt_t(R['start'])}?")
    for t in state["transformer"].values():
        if m and t.get("available") and any(r["start"] < m["start"] for r in t["alarm_runs"]):
            q.append("Did a transformer alarm before the incident mark a precursor?")
            break
    return q


# ---------------------------------------------------------------- nodes
def intake(state: InvestigationState, config) -> dict:
    tb, _, cfg = _conf(config)
    ctx = state["ctx"]
    marked = ctx.get("start") is not None and ctx["start"] < tb.asof
    lo = ctx["start"] if marked else tb.asof - int(cfg["intake_h"] * 3600)
    res = tb.call("get_historical_data", lo, tb.asof)
    s = res["summary"]
    regions = {"R1": {"id": "R1", **s}}
    reason = "Read the marked region." if marked else f"Read the {cfg['intake_h']} h before the replay time."
    row = _row(1, "intake", reason, "get_historical_data", {"start": res["span"][0], "end": res["span"][1]},
               _region_text("R1", s, tb.kind), res["ms"], res["cached"])
    return {"regions": regions, "main_region": "R1", "anomalies": _anomalies(regions), "graphs": {}, "transformer": {},
            "candidates": [], "questions": [], "step": 0, "idle": 0, "seen": [res["key"]], "trace": [row]}


def _valid(d: dict, v: dict) -> str | None:
    if not isinstance(d, dict):
        return "decision is not an object"
    if "finish" in d:
        return None
    calls = d.get("calls")
    if not calls or not isinstance(calls, list) or len(calls) > 2:
        return "a decision needs one or two tool calls, or finish"
    for c in calls:
        t, a = c.get("tool"), c.get("args") or {}
        if t not in TOOLS or t == "finish":
            return f"unknown tool {t!r}"
        if t == "build_evidence_graph" and a.get("region") not in v["regions"]:
            return f"unknown region {a.get('region')!r}"
        if t in ("get_historical_data", "transformer_inference"):
            if not all(isinstance(a.get(k), (int, float)) for k in ("start", "end")) or a["start"] >= a["end"]:
                return f"{t} needs numeric start < end"
    return None


def investigator(state: InvestigationState, config) -> dict:
    tb, ctrl, cfg = _conf(config)
    step, n = state["step"], cfg["max_steps"]
    who = getattr(ctrl, "name", "controller")
    if step >= n:
        d, who = finish(f"Step limit ({n}) reached.", _questions(state)), "limit"
    elif cfg.get("idle_steps_stop") and state["idle"] >= cfg["idle_steps_stop"]:
        d, who = finish(f"The last {state['idle']} steps added nothing new.", _questions(state)), "limit"
    else:
        v = view(state, tb, cfg)
        err = None
        try:
            d = ctrl.decide(v)
            err = _valid(d, v)
        except Exception as e:  # a failing controller hands this step to the rule controller
            err = f"{type(e).__name__}: {e}"
        if err:
            if who == "rule":
                d = finish(f"Controller error ({err}).")
            else:
                d = RuleController(cfg).decide(v)
                d["reason"] = f"{who} failed ({err}); rule controller: {d['reason']}"
                who = "rule"
    d = {**d, "decided_by": who}
    if "finish" in d:
        f = d["finish"]
        row = _row(step + 2, who, d["reason"], "finish",
                   {"reason": f["reason"], "open_questions": f.get("open_questions", [])}, f["reason"])
        stop = {"reason": f["reason"], "decided_by": who, "open_questions": f.get("open_questions", []),
                "step_limit_reached": who == "limit" and step >= n}
        return {"decision": d, "trace": [row], "stop": stop}
    return {"decision": d, "step": step + 1}


def route(state: InvestigationState) -> str:
    return "tools" if state["decision"].get("calls") else "ranking"


def tools(state: InvestigationState, config) -> dict:
    tb, _, cfg = _conf(config)
    d = state["decision"]
    regions = copy.deepcopy(state["regions"])
    graphs, transformer = dict(state["graphs"]), dict(state["transformer"])
    seen = list(state["seen"])
    main = state["main_region"]
    rows, new = [], False
    for c in d["calls"][:2]:
        tool, args = c["tool"], dict(c.get("args") or {})
        try:
            if tool == "get_historical_data":
                lo, hi, notes = tb.clip(args["start"], args["end"])
                rid, span, changed, absorbed = _merge_region(regions, main, lo, hi)
                res = tb.call(tool, *span)
                for k in absorbed:
                    regions.pop(k, None)
                    graphs.pop(k, None)
                regions[rid] = {"id": rid, **res["summary"]}
                text = (f"merged into {rid}: " if rid in state["regions"] and changed else "") + _region_text(rid, res["summary"], tb.kind)
                new_here = changed
            elif tool == "build_evidence_graph":
                R = regions[args["region"]]
                res = tb.call(tool, R["start"], R["end"])
                graphs[args["region"]] = res["summary"]
                text, notes = _graph_text(args["region"], res["summary"], tb.kind), res["notes"]
                new_here = res["key"] not in seen
            else:
                res = tb.call(tool, args["start"], args["end"])
                transformer[f"{res['span'][0]}-{res['span'][1]}"] = res["summary"]
                text, notes = _tr_text(res["summary"]), res["notes"]
                new_here = res["key"] not in seen
            repeat = res["key"] in seen
            if not repeat:
                seen.append(res["key"])
            new = new or new_here
            rows.append(_row(state["step"] + 1, d["decided_by"], d.get("reason", ""), tool,
                             {**args, **({"clipped_to": res["span"]} if notes else {})},
                             text + (f" [{'; '.join(notes)}]" if notes else "") + (" (repeat, from cache)" if repeat else ""),
                             res["ms"], res["cached"], repeat))
        except Exception as e:  # a failing tool is reported in the trace and still uses up the step
            rows.append(_row(state["step"] + 1, d["decided_by"], d.get("reason", ""), tool, args, "no result", 0.0,
                             status=f"error: {type(e).__name__}: {e}"))
    out = {"regions": regions, "graphs": graphs, "transformer": transformer, "seen": seen,
           "idle": 0 if new else state["idle"] + 1, "trace": rows, "anomalies": _anomalies(regions),
           "candidates": _candidates(graphs, main)}
    out["questions"] = _questions({**state, **out})
    return out


def _union_samples(tb: Toolbox, spans: list[tuple[int, int]]):
    e, s, a = [], [], []
    for lo, hi in spans:
        h = tb.get("transformer_inference", lo, hi)
        if h and h["full"]["available"]:
            e += h["full"]["e"]
            s += h["full"]["score"]
            a += h["full"]["alarm"]
    if not e:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    e, s, a = np.asarray(e, np.int64), np.asarray(s, float), np.asarray(a, bool)
    e, i = np.unique(e, return_index=True)
    return e, s[i], a[i]


def ranking_node(state: InvestigationState, config) -> dict:
    tb, _, cfg = _conf(config)
    t0 = time.perf_counter()
    rows, transformer, graphs = [], dict(state["transformer"]), dict(state["graphs"])
    nstep = max([r["step"] for r in state["trace"]] + [1]) + 1
    R = state["regions"][state["main_region"]]
    g = graphs.get(state["main_region"])
    span = (g["start"], g["end"]) if g else (R["start"], R["end"])
    G = tb.get("build_evidence_graph", *span)
    if G is None:   # the controller finished without a graph: ranking needs one, so build it (deterministic)
        res = tb.call("build_evidence_graph", *span)
        G = {"full": res["full"]}
        graphs[state["main_region"]] = res["summary"]
        rows.append(_row(nstep, "ranking", "Ranking needs an evidence graph of the main region.", "build_evidence_graph",
                         {"region": state["main_region"]}, _graph_text(state["main_region"], res["summary"], tb.kind),
                         res["ms"], res["cached"]))
    inc = next((i for i in G["full"]["incidents"] if i["main"]), None)
    result, runs, tr_info = None, None, {}
    if inc:
        # transformer scores from 2 h before the incident, but never before the investigated region
        lo = max(tb.cap, R["start"], inc["start"] - int(cfg["transformer_cover_before_h"] * 3600))
        spans = [tuple(map(int, k.split("-"))) for k in transformer]
        gap = uncovered(spans, lo, tb.asof)
        if gap:  # make sure the transformer was read around the incident (deterministic, recorded in the trace)
            res = tb.call("transformer_inference", *gap)
            transformer[f"{res['span'][0]}-{res['span'][1]}"] = res["summary"]
            spans.append(tuple(res["span"]))
            rows.append(_row(nstep, "ranking", "Ranking needs the transformer around the main incident.",
                             "transformer_inference", {"start": gap[0], "end": gap[1]}, _tr_text(res["summary"]),
                             res["ms"], res["cached"]))
        e, s, a = _union_samples(tb, spans)
        k = (e >= lo) & (e <= tb.asof)
        h = tb.transformer_horizon()
        tr_info = {"model": cfg["transformer_model"], "horizon_min": h, "samples_near_incident": int(k.sum())}
        if k.any():
            runs = alarm_runs(e[k], a[k], s[k], cfg["alarm_gap_min"] * 60)
            tr_info["alarm_runs"] = runs[-6:]
        result = RK.rank(inc["categories"], runs, cfg)
    ranked = [] if not result else [{k: r[k] for k in ("category", "name", "score", "score_without_transformer",
                                                       "components", "first_seen", "first_entity", "first_line")}
                                    for r in result["ranking"]]
    text = (" · ".join(f"{r['name']} {r['score']:.2f}" for r in ranked[:4]) if ranked else "no main incident: nothing to rank")
    if result and result["depends_on_transformer"]:
        text += f" (without the transformer: {result['top_without_transformer']['name']} first)"
    rows.append(_row(nstep, "ranking", "Deterministic score: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                                         (result or {}).get("weights", cfg["weights"]).items()),
                     "ranking", {}, text, round((time.perf_counter() - t0) * 1000, 1)))
    info = {"result": result, "incident": inc, "runs": runs, "transformer": tr_info}
    return {"ranking": ranked, "ranking_info": info, "trace": rows, "transformer": transformer, "graphs": graphs}


def evidence_node(state: InvestigationState, config) -> dict:
    tb, _, cfg = _conf(config)
    t0 = time.perf_counter()
    info = state["ranking_info"]
    R = state["regions"][state["main_region"]]
    stop = state.get("stop", {})
    who = sorted({r["decided_by"] for r in state["trace"] if r["decided_by"] not in ("intake", "ranking", "limit")})
    inv = {"steps": state["step"], "max_steps": cfg["max_steps"], "decided_by": who or ["rule"],
           "lookback_h": round((tb.asof - R["start"]) / 3600, 2), "region": [R["start"], R["end"]],
           "regions": {k: [r["start"], r["end"]] for k, r in state["regions"].items()},
           "stop_reason": stop.get("reason"), "stopped_by": stop.get("decided_by"),
           "open_questions": stop.get("open_questions") or state.get("questions", []),
           "step_limit_reached": bool(stop.get("step_limit_reached")),
           "lookback_cap_reached": R["start"] <= tb.cap}
    nstep = max(r["step"] for r in state["trace"]) + 1
    rep = RP.build(tb.system, info["incident"], info["result"], info["runs"], info["transformer"], inv, [], cfg)
    c = rep["confidence"]
    row = _row(nstep, "evidence", "Select evidence for the top candidate and set confidence (rule of thumb).",
               "evidence_selection", {},
               f"{len(rep['supporting'])} supporting, {len(rep['contradicting'])} contradicting; "
               + (f"root cause {rep['root_cause']['name'].lower()}, confidence {c['level']}" if rep["root_cause"]
                  else "insufficient evidence: no root cause named"), round((time.perf_counter() - t0) * 1000, 1))
    rep["trace"] = [{k: v for k, v in r.items() if k not in ("agent", "result")} for r in state["trace"] + [row]]
    return {"report": rep, "trace": [row]}


@lru_cache(maxsize=1)
def graph():
    g = StateGraph(InvestigationState)
    g.add_node("intake", intake)
    g.add_node("investigator", investigator)
    g.add_node("tools", tools)
    g.add_node("ranking", ranking_node)
    g.add_node("evidence", evidence_node)
    g.add_edge(START, "intake")
    g.add_edge("intake", "investigator")
    g.add_conditional_edges("investigator", route, {"tools": "tools", "ranking": "ranking"})
    g.add_edge("tools", "investigator")
    g.add_edge("ranking", "evidence")
    g.add_edge("evidence", END)
    return g.compile()


def investigate(system: str, asof: int, horizon: int = 120, start: int | None = None, controller=None,
                toolbox: Toolbox | None = None, cfg: dict | None = None) -> dict:
    """Run one investigation; returns the final state (report in state['report'])."""
    cfg = cfg or CONFIG
    tb = toolbox or Toolbox(system, asof, horizon, cfg)
    ctrl = controller or RuleController(cfg)
    ctx = {"system": system, "asof": int(asof), "horizon": horizon, "start": start,
           "max_lookback_h": cfg["max_lookback_h"], "max_steps": cfg["max_steps"]}
    return graph().invoke({"ctx": ctx, "trace": []},
                          config={"configurable": {"toolbox": tb, "controller": ctrl, "cfg": cfg},
                                  "recursion_limit": 4 * cfg["max_steps"] + 20})
