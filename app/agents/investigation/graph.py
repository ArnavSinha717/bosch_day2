"""The correlation investigation as a LangGraph graph (plan sections 2 and 3).

    START -> intake -> investigator --tool calls--> tools -> investigator ...
                                   --finish / step limit / nothing new--> ranking -> evidence -> END

intake        reads the 2 h before the replay time (or the marked region): region R1
investigator  asks the controller (the language model, or the rule controller without a key) for the next step from
              a compact view of the state; stops at the step limit or after two steps that added nothing
tools         runs the requested tools through the cache and time fence, merges overlapping regions
ranking       deterministic root-cause ranking of the main incident's categories and precursor initiators (ranking.py)
evidence      deterministic evidence selection and the final report (report.py)

Reads only through the Toolbox (tools.py). `investigate()` returns the final state; the report is state["report"].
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
from app.agents.investigation.llm_controller import default_controller
from app.agents.investigation.tools import BIN, TOOLS, Toolbox, alarm_runs, fmt_t, span_text

HOUR_S = 3600
MAX_ANOMALIES_IN_STATE = 24      # the latest anomaly points kept for the controller; older ones add little
MAX_CALLS_PER_STEP = 2           # plan section 5: one or two tool calls per step
RANKING_TEXT_CANDIDATES = 4      # candidates named in the ranking trace row
ALARM_RUNS_IN_REPORT = 6         # the latest alarm runs listed in the report
NOT_INVESTIGATORS = ("intake", "ranking", "limit")   # trace rows that are not controller decisions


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


def _settings(config) -> tuple[Toolbox, object, dict]:
    """The toolbox, controller and config of this run."""
    configurable = config["configurable"]
    return configurable["toolbox"], configurable["controller"], configurable.get("cfg") or CONFIG


def _trace_row(step: int, decided_by: str, reason: str, tool: str, args: dict, summary: str, ms: float = 0.0,
               cached: bool = False, repeat: bool = False, status: str = "ok") -> dict:
    """One trace row. Also carries the original agents' trace fields (agent, tool, args, result, status, ms)."""
    return {"step": step, "decided_by": decided_by, "reason": reason, "tool": tool, "args": args, "summary": summary,
            "ms": ms, "cached": cached, "repeat": repeat, "status": status, "agent": "correlation", "result": summary}


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _main_incident(graph_summary: dict | None) -> dict | None:
    return next((i for i in (graph_summary or {}).get("incidents", []) if i["main"]), None)


# ---------------------------------------------------------------- summaries as text (trace) and view (controller)
def _region_text(region_id: str, summary: dict, kind: str = "node") -> str:
    anomalies = len(summary["anomalies"])
    return (f"{region_id} {span_text(summary['start'], summary['end'])} ({summary['hours']:g} h): "
            f"{summary['lines']:,} lines, {summary['error_lines']:,} error-like, "
            f"{summary['error_like_streams']:,} error streams on {summary['nodes']:,} {kind}s; "
            f"{anomalies} anomaly point{'s' if anomalies != 1 else ''}; "
            f"quiet lead-in: {'yes' if summary['quiet_lead_in'] else 'no'}")


def _graph_text(region_id: str, summary: dict, kind: str = "node") -> str:
    main = _main_incident(summary)
    if not main:
        return f"{region_id}: {summary['groups']} groups, {summary['significant_incidents']} significant; no main incident"
    text = (f"{region_id}: {summary['significant_incidents']} significant incidents; "
            f"main: {main['title'].lower()} from {fmt_t(main['start'])}")
    if main["starts_at_region_edge"]:
        text += ", at the region edge"
    if main["initiators"]:
        first = main["initiators"][0]
        text += (f"; first: {first['name'].lower()} on {first['first_node']} {fmt_t(first['first_seen'])}, "
                 f"first on {first['first_on_nodes']}/{first['multi_type_nodes']} multi-category {kind}s")
    return text


def _transformer_text(summary: dict) -> str:
    span = span_text(summary["start"], summary["end"])
    if not summary["available"]:
        return f"{span}: no recorded scores ({summary.get('why_missing', '')})"
    runs = summary["alarm_runs"]
    total = summary["alarm_runs_total"]
    text = f"{span}: {summary['samples']} samples, {total} alarm run{'s' if total != 1 else ''}"
    if runs:
        text += f" (latest from {fmt_t(runs[-1]['start'])})"
    return text + f", max score {summary['max_score']:.2f} at {fmt_t(summary['max_t'])}"


def view(state: dict, toolbox: Toolbox, cfg: dict) -> dict:
    """The compact state a controller sees: counts, categories, times and line numbers, never raw log text."""
    return {"system": toolbox.system, "replay_time": toolbox.asof, "lookback_cap": toolbox.cap,
            "step": state["step"] + 1, "max_steps": cfg["max_steps"], "main_region": state["main_region"],
            "regions": copy.deepcopy(state["regions"]), "graphs": copy.deepcopy(state["graphs"]),
            "transformer": [copy.deepcopy(summary) for summary in state["transformer"].values()],
            "anomalies": list(state.get("anomalies", [])), "candidates": list(state.get("candidates", [])),
            "questions": list(state.get("questions", [])), "tools": list(TOOLS)}


# ---------------------------------------------------------------- state helpers
def _merge_region(regions: dict, main: str, lo: int, hi: int) -> tuple[str, list[int], bool, list[str]]:
    """Merge [lo, hi] with every region it overlaps or touches. Returns (id, span, changed, absorbed ids)."""
    touching = [rid for rid, region in regions.items() if lo <= region["end"] + BIN and hi >= region["start"] - BIN]
    if not touching:
        return f"R{len(regions) + 1}", [lo, hi], True, []
    keep = main if main in touching else sorted(touching)[0]
    start = min([lo] + [regions[rid]["start"] for rid in touching])
    end = max([hi] + [regions[rid]["end"] for rid in touching])
    changed = [start, end] != [regions[keep]["start"], regions[keep]["end"]] or len(touching) > 1
    return keep, [start, end], changed, [rid for rid in touching if rid != keep]


def _anomalies(regions: dict) -> list[dict]:
    """Anomaly points of all regions, deduplicated, latest last."""
    points = {(p["detector"], p["t"]): p for region in regions.values() for p in region.get("anomalies", [])}
    return sorted(points.values(), key=lambda p: p["t"])[-MAX_ANOMALIES_IN_STATE:]


def ranking_candidates(incidents: list[dict]) -> list[dict]:
    """The main incident's categories plus the initiator of each precursor incident (plan section 6)."""
    main = next((i for i in incidents if i["main"]), None)
    if main is None:
        return []
    first_seen = min(c["first_seen"] for c in main["categories"])
    candidates = [{**c, "id": c["category"], "first_in_incident": c["first_seen"] == first_seen}
                  for c in main["categories"]]
    for incident in incidents:
        if not incident.get("precursor"):
            continue
        by_category = {c["category"]: c for c in incident["categories"]}
        initiator = next((by_category[k] for k in incident["candidates"] if k in by_category), None)
        if initiator is None:
            continue
        precursor = {k: incident[k] for k in ("key", "title", "end", "gap_min", "shared_nodes", "shared_categories")}
        # an initiator of an earlier incident came before the whole main incident, so it counts as first
        candidates.append({**initiator, "id": f"{initiator['category']}@{incident['key']}", "first_in_incident": True,
                           "precursor": precursor})
    return candidates


def _candidates(graphs: dict, main_region: str) -> list[dict]:
    """The candidates a controller sees: initiators of the main incident and of its precursor incidents."""
    incidents = (graphs.get(main_region) or {}).get("incidents", [])
    main = next((i for i in incidents if i["main"]), None)
    if not main:
        return []
    candidates = [{"incident": main["key"], **initiator} for initiator in main["initiators"]]
    for incident in incidents:
        if incident.get("precursor") and incident["initiators"]:
            candidates.append({"incident": incident["key"], "precursor": True, **incident["initiators"][0]})
    return candidates


def _questions(state: dict) -> list[str]:
    """Open questions about the main incident: did it start earlier, did an alarm mark a precursor?"""
    region = state["regions"][state["main_region"]]
    main = _main_incident(state["graphs"].get(state["main_region"]))
    questions = []
    if main and main["starts_at_region_edge"]:
        questions.append(f"Did the main incident start before {fmt_t(region['start'])}?")
    for summary in state["transformer"].values():
        if main and summary.get("available") and any(run["start"] < main["start"] for run in summary["alarm_runs"]):
            questions.append("Did a transformer alarm before the incident mark a precursor?")
            break
    return questions


# ---------------------------------------------------------------- intake
def intake(state: InvestigationState, config) -> dict:
    """Read the 2 h before the replay time, or the marked region, as region R1."""
    toolbox, _, cfg = _settings(config)
    ctx = state["ctx"]
    marked = ctx.get("start") is not None and ctx["start"] < toolbox.asof
    lo = ctx["start"] if marked else toolbox.asof - int(cfg["intake_h"] * HOUR_S)
    result = toolbox.call("get_historical_data", lo, toolbox.asof)
    regions = {"R1": {"id": "R1", **result["summary"]}}
    reason = "Read the marked region." if marked else f"Read the {cfg['intake_h']} h before the replay time."
    row = _trace_row(1, "intake", reason, "get_historical_data", {"start": result["span"][0], "end": result["span"][1]},
                     _region_text("R1", result["summary"], toolbox.kind), result["ms"], result["cached"])
    return {"regions": regions, "main_region": "R1", "anomalies": _anomalies(regions), "graphs": {}, "transformer": {},
            "candidates": [], "questions": [], "step": 0, "idle": 0, "seen": [result["key"]], "trace": [row]}


# ---------------------------------------------------------------- investigator
def _invalid_reason(decision: dict, current_view: dict) -> str | None:
    """Why a controller decision cannot be run, or None when it is valid."""
    if not isinstance(decision, dict):
        return "decision is not an object"
    if "finish" in decision:
        return None
    calls = decision.get("calls")
    if not calls or not isinstance(calls, list) or len(calls) > MAX_CALLS_PER_STEP:
        return "a decision needs one or two tool calls, or finish"
    for call in calls:
        tool, args = call.get("tool"), call.get("args") or {}
        if tool not in TOOLS or tool == "finish":
            return f"unknown tool {tool!r}"
        if tool == "build_evidence_graph" and args.get("region") not in current_view["regions"]:
            return f"unknown region {args.get('region')!r}"
        if tool in ("get_historical_data", "transformer_inference"):
            numeric = all(isinstance(args.get(k), (int, float)) for k in ("start", "end"))
            if not numeric or args["start"] >= args["end"]:
                return f"{tool} needs numeric start < end"
    return None


def _forced_stop(state: InvestigationState, cfg: dict) -> dict | None:
    """A finish decision when the step limit or the idle limit is reached, else None."""
    if state["step"] >= cfg["max_steps"]:
        return finish(f"Step limit ({cfg['max_steps']}) reached.", _questions(state))
    if cfg.get("idle_steps_stop") and state["idle"] >= cfg["idle_steps_stop"]:
        return finish(f"The last {state['idle']} steps added nothing new.", _questions(state))
    return None


def _ask_controller(controller, current_view: dict, cfg: dict) -> tuple[dict, str]:
    """The controller's decision and who made it; a failing controller hands the step to the rule controller."""
    error = None
    try:
        decision = controller.decide(current_view)
        error = _invalid_reason(decision, current_view)
    except Exception as e:  # any controller failure (provider, timeout, bad answer) must not stop the investigation
        error = f"{type(e).__name__}: {e}"
    decided_by = getattr(controller, "name", "controller")   # a language model learns its provider on the first call
    if not error:
        return decision, decided_by
    if decided_by == "rule":
        return finish(f"Controller error ({error})."), decided_by
    decision = RuleController(cfg).decide(current_view)
    decision["reason"] = f"{decided_by} failed ({error}); rule controller: {decision['reason']}"
    return decision, "rule"


def investigator(state: InvestigationState, config) -> dict:
    """Decide the next step: one or two tool calls, or finish."""
    toolbox, controller, cfg = _settings(config)
    step = state["step"]
    decision = _forced_stop(state, cfg)
    if decision is not None:
        decided_by = "limit"
    else:
        decision, decided_by = _ask_controller(controller, view(state, toolbox, cfg), cfg)
    decision = {**decision, "decided_by": decided_by}
    if "finish" not in decision:
        return {"decision": decision, "step": step + 1}
    done = decision["finish"]
    questions = done.get("open_questions", [])
    row = _trace_row(step + 2, decided_by, decision["reason"], "finish",
                     {"reason": done["reason"], "open_questions": questions}, done["reason"])
    stop = {"reason": done["reason"], "decided_by": decided_by, "open_questions": questions,
            "step_limit_reached": decided_by == "limit" and step >= cfg["max_steps"]}
    return {"decision": decision, "trace": [row], "stop": stop}


def route(state: InvestigationState) -> str:
    """Tool calls go to the tools node; finish, the step limit or nothing new go to ranking."""
    return "tools" if state["decision"].get("calls") else "ranking"


# ---------------------------------------------------------------- tools
def _read_history(toolbox: Toolbox, work: dict, original_regions: dict, args: dict) -> tuple[dict, str, list, bool]:
    """get_historical_data: read the span, merged with any region it touches."""
    lo, hi, notes = toolbox.clip(args["start"], args["end"])
    region_id, span, changed, absorbed = _merge_region(work["regions"], work["main"], lo, hi)
    result = toolbox.call("get_historical_data", *span)
    for old_id in absorbed:
        work["regions"].pop(old_id, None)
        work["graphs"].pop(old_id, None)
    work["regions"][region_id] = {"id": region_id, **result["summary"]}
    merged = region_id in original_regions and changed
    text = ("merged into " + region_id + ": " if merged else "") + _region_text(region_id, result["summary"], toolbox.kind)
    return result, text, notes, changed


def _build_graph(toolbox: Toolbox, work: dict, args: dict) -> tuple[dict, str, list, bool]:
    """build_evidence_graph on a region already read."""
    region = work["regions"][args["region"]]
    result = toolbox.call("build_evidence_graph", region["start"], region["end"])
    work["graphs"][args["region"]] = result["summary"]
    text = _graph_text(args["region"], result["summary"], toolbox.kind)
    return result, text, result["notes"], result["key"] not in work["seen"]


def _read_transformer(toolbox: Toolbox, work: dict, args: dict) -> tuple[dict, str, list, bool]:
    """transformer_inference on a span."""
    result = toolbox.call("transformer_inference", args["start"], args["end"])
    work["transformer"][f"{result['span'][0]}-{result['span'][1]}"] = result["summary"]
    return result, _transformer_text(result["summary"]), result["notes"], result["key"] not in work["seen"]


def tools(state: InvestigationState, config) -> dict:
    """Run the decision's tool calls through the cache and time fence; a repeated call is marked and still counts."""
    toolbox, _, _ = _settings(config)
    decision = state["decision"]
    work = {"regions": copy.deepcopy(state["regions"]), "graphs": dict(state["graphs"]),
            "transformer": dict(state["transformer"]), "seen": list(state["seen"]), "main": state["main_region"]}
    rows, added_something = [], False
    for call in decision["calls"][:MAX_CALLS_PER_STEP]:
        tool, args = call["tool"], dict(call.get("args") or {})
        try:
            if tool == "get_historical_data":
                result, text, notes, new_here = _read_history(toolbox, work, state["regions"], args)
            elif tool == "build_evidence_graph":
                result, text, notes, new_here = _build_graph(toolbox, work, args)
            else:
                result, text, notes, new_here = _read_transformer(toolbox, work, args)
            repeat = result["key"] in work["seen"]
            if not repeat:
                work["seen"].append(result["key"])
            added_something = added_something or new_here
            shown_args = {**args, **({"clipped_to": result["span"]} if notes else {})}
            summary = text + (f" [{'; '.join(notes)}]" if notes else "") + (" (repeat, from cache)" if repeat else "")
            rows.append(_trace_row(state["step"] + 1, decision["decided_by"], decision.get("reason", ""), tool,
                                   shown_args, summary, result["ms"], result["cached"], repeat))
        except Exception as e:  # a failing tool is reported in the trace and still uses up the step
            rows.append(_trace_row(state["step"] + 1, decision["decided_by"], decision.get("reason", ""), tool, args,
                                   "no result", 0.0, status=f"error: {type(e).__name__}: {e}"))
    update = {"regions": work["regions"], "graphs": work["graphs"], "transformer": work["transformer"],
              "seen": work["seen"], "idle": 0 if added_something else state["idle"] + 1, "trace": rows,
              "anomalies": _anomalies(work["regions"]), "candidates": _candidates(work["graphs"], work["main"])}
    update["questions"] = _questions({**state, **update})
    return update


# ---------------------------------------------------------------- ranking
def _union_samples(toolbox: Toolbox, spans: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transformer samples (times, scores, alarm flags) of every span read so far, deduplicated by time."""
    times, scores, alarms = [], [], []
    for lo, hi in spans:
        cached = toolbox.get("transformer_inference", lo, hi)
        if cached and cached["full"]["available"]:
            times += cached["full"]["e"]
            scores += cached["full"]["score"]
            alarms += cached["full"]["alarm"]
    if not times:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    times, scores, alarms = np.asarray(times, np.int64), np.asarray(scores, float), np.asarray(alarms, bool)
    times, first_index = np.unique(times, return_index=True)
    return times, scores[first_index], alarms[first_index]


def _main_region_graph(state: InvestigationState, toolbox: Toolbox, graphs: dict, rows: list, step: int) -> dict:
    """The full evidence graph of the main region; built here if the controller finished without one."""
    main_region = state["main_region"]
    region = state["regions"][main_region]
    summary = graphs.get(main_region)
    span = (summary["start"], summary["end"]) if summary else (region["start"], region["end"])
    cached = toolbox.get("build_evidence_graph", *span)
    if cached is not None:
        return cached["full"]
    result = toolbox.call("build_evidence_graph", *span)
    graphs[main_region] = result["summary"]
    rows.append(_trace_row(step, "ranking", "Ranking needs an evidence graph of the main region.", "build_evidence_graph",
                           {"region": main_region}, _graph_text(main_region, result["summary"], toolbox.kind),
                           result["ms"], result["cached"]))
    return result["full"]


def _transformer_near(toolbox: Toolbox, cfg: dict, transformer: dict, lo: int, rows: list,
                      step: int) -> tuple[list | None, dict]:
    """Alarm runs from lo to the replay time (None without samples) and what the report says about them. Reads the
    transformer for any part of that span not read yet, and records it in the trace."""
    spans = [tuple(map(int, key.split("-"))) for key in transformer]
    gap = uncovered(spans, lo, toolbox.asof)
    if gap:
        result = toolbox.call("transformer_inference", *gap)
        transformer[f"{result['span'][0]}-{result['span'][1]}"] = result["summary"]
        spans.append(tuple(result["span"]))
        rows.append(_trace_row(step, "ranking", "Ranking needs the transformer around the main incident.",
                               "transformer_inference", {"start": gap[0], "end": gap[1]},
                               _transformer_text(result["summary"]), result["ms"], result["cached"]))
    times, scores, alarms = _union_samples(toolbox, spans)
    near = (times >= lo) & (times <= toolbox.asof)
    info = {"model": cfg["transformer_model"], "horizon_min": toolbox.transformer_horizon(),
            "samples_near_incident": int(near.sum())}
    if not near.any():
        return None, info
    runs = alarm_runs(times[near], alarms[near], scores[near], cfg["alarm_gap_min"] * 60)
    info["alarm_runs"] = runs[-ALARM_RUNS_IN_REPORT:]
    return runs, info


def _ranked_rows(result: dict | None, incident: dict | None) -> list[dict]:
    """The ranking as kept in the state: scores, components and first appearance of each candidate."""
    if not result:
        return []
    fields = ("id", "category", "name", "score", "score_without_transformer", "components", "first_seen",
              "first_entity", "first_line")
    rows = []
    for candidate in result["ranking"]:
        row = {k: candidate[k] for k in fields}
        if candidate.get("precursor"):
            row |= {"precursor_of": incident["key"], "precursor_incident": candidate["precursor"]["key"]}
        rows.append(row)
    return rows


def _ranking_row(step: int, ranked: list[dict], result: dict | None, cfg: dict, started: float) -> dict:
    if ranked:
        text = " · ".join(f"{row['name']} {row['score']:.2f}" for row in ranked[:RANKING_TEXT_CANDIDATES])
    else:
        text = "no main incident: nothing to rank"
    if result and result["winner_differs_without_transformer"]:
        text += f" (without the transformer: {result['top_without_transformer']['name']} first)"
    weights = (result or {}).get("weights", cfg["weights"])
    reason = "Deterministic score: " + ", ".join(f"{name} {weight:.2f}" for name, weight in weights.items())
    return _trace_row(step, "ranking", reason, "ranking", {}, text, _elapsed_ms(started))


def ranking_node(state: InvestigationState, config) -> dict:
    """Rank the root-cause candidates of the main incident (deterministic score, ranking.py)."""
    toolbox, _, cfg = _settings(config)
    started = time.perf_counter()
    rows, transformer, graphs = [], dict(state["transformer"]), dict(state["graphs"])
    step = max([row["step"] for row in state["trace"]] + [1]) + 1
    region = state["regions"][state["main_region"]]
    full_graph = _main_region_graph(state, toolbox, graphs, rows, step)
    incident = next((i for i in full_graph["incidents"] if i["main"]), None)
    result, runs, transformer_info = None, None, {}
    if incident:
        candidates = ranking_candidates(full_graph["incidents"])
        earliest = min([incident["start"]] + [c["first_seen"] for c in candidates if c.get("precursor")])
        # transformer scores from 2 h before the earliest candidate, but never before the investigated region
        lo = max(toolbox.cap, region["start"], earliest - int(cfg["transformer_cover_before_h"] * HOUR_S))
        runs, transformer_info = _transformer_near(toolbox, cfg, transformer, lo, rows, step)
        result = RK.rank(candidates, runs, cfg)
    ranked = _ranked_rows(result, incident)
    rows.append(_ranking_row(step, ranked, result, cfg, started))
    info = {"result": result, "incident": incident, "runs": runs, "transformer": transformer_info}
    return {"ranking": ranked, "ranking_info": info, "trace": rows, "transformer": transformer, "graphs": graphs}


# ---------------------------------------------------------------- evidence
def _investigation_summary(state: InvestigationState, toolbox: Toolbox, cfg: dict) -> dict:
    """How the investigation went: steps, who decided, look-back, why it stopped, what is still open."""
    region = state["regions"][state["main_region"]]
    stop = state.get("stop", {})
    deciders = sorted({row["decided_by"] for row in state["trace"] if row["decided_by"] not in NOT_INVESTIGATORS})
    return {"steps": state["step"], "max_steps": cfg["max_steps"], "decided_by": deciders or ["rule"],
            "lookback_h": round((toolbox.asof - region["start"]) / HOUR_S, 2), "region": [region["start"], region["end"]],
            "regions": {rid: [r["start"], r["end"]] for rid, r in state["regions"].items()},
            "stop_reason": stop.get("reason"), "stopped_by": stop.get("decided_by"),
            "open_questions": stop.get("open_questions") or state.get("questions", []),
            "step_limit_reached": bool(stop.get("step_limit_reached")),
            "lookback_cap_reached": region["start"] <= toolbox.cap}


def evidence_node(state: InvestigationState, config) -> dict:
    """Select the evidence for the top candidate, set the confidence and assemble the report (report.py)."""
    toolbox, _, cfg = _settings(config)
    started = time.perf_counter()
    info = state["ranking_info"]
    summary = _investigation_summary(state, toolbox, cfg)
    step = max(row["step"] for row in state["trace"]) + 1
    report = RP.build(toolbox.system, info["incident"], info["result"], info["runs"], info["transformer"], summary, [],
                      cfg)
    if report["root_cause"]:
        outcome = f"root cause {report['root_cause']['name'].lower()}, confidence {report['confidence']['level']}"
    else:
        outcome = "insufficient evidence: no root cause named"
    row = _trace_row(step, "evidence", "Select evidence for the top candidate and set confidence (rule of thumb).",
                     "evidence_selection", {},
                     f"{len(report['supporting'])} supporting, {len(report['contradicting'])} contradicting; {outcome}",
                     _elapsed_ms(started))
    report["trace"] = [{k: v for k, v in r.items() if k not in ("agent", "result")} for r in state["trace"] + [row]]
    return {"report": report, "trace": [row]}


# ---------------------------------------------------------------- graph
@lru_cache(maxsize=1)
def graph():
    """The compiled investigation graph (one for every run)."""
    builder = StateGraph(InvestigationState)
    builder.add_node("intake", intake)
    builder.add_node("investigator", investigator)
    builder.add_node("tools", tools)
    builder.add_node("ranking", ranking_node)
    builder.add_node("evidence", evidence_node)
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "investigator")
    builder.add_conditional_edges("investigator", route, {"tools": "tools", "ranking": "ranking"})
    builder.add_edge("tools", "investigator")
    builder.add_edge("ranking", "evidence")
    builder.add_edge("evidence", END)
    return builder.compile()


def investigate(system: str, asof: int, horizon: int = 120, start: int | None = None, controller=None,
                toolbox: Toolbox | None = None, cfg: dict | None = None) -> dict:
    """Run one investigation; returns the final state (report in state['report'])."""
    cfg = cfg or CONFIG
    toolbox = toolbox or Toolbox(system, asof, horizon, cfg)
    controller = controller or default_controller(cfg)
    ctx = {"system": system, "asof": int(asof), "horizon": horizon, "start": start,
           "max_lookback_h": cfg["max_lookback_h"], "max_steps": cfg["max_steps"]}
    # each step is at most investigator + tools; the rest is intake, ranking and evidence
    recursion_limit = 4 * cfg["max_steps"] + 20
    return graph().invoke({"ctx": ctx, "trace": []},
                          config={"configurable": {"toolbox": toolbox, "controller": controller, "cfg": cfg},
                                  "recursion_limit": recursion_limit})
