"""Correlation investigation (Build 1, BGL scope): time fence, loop bound, routing, rule controller, look-back, insufficient
evidence, ranking and report shape. The first group runs on synthetic tool results (the real Toolbox cache, clip and
fence, with the data access replaced); the second group runs on the real tables when they are built."""
import numpy as np
import pytest

from app.agents.investigation import ranking as RK
from app.agents.investigation import report as RP
from app.agents.investigation.config import CONFIG
from app.agents.investigation.controller import RuleController, call, uncovered
from app.agents.investigation.graph import investigate, investigator, route
from app.agents.investigation.tools import Toolbox, alarm_runs, cache_clear
from app import llm
from app.agents.investigation.llm_controller import InvalidDecision, LLMController, decision_from_reply, default_controller
from lp2.uidata import UI

need_ui = pytest.mark.skipif(not (UI / "bgl_streams.parquet").exists(), reason="BGL UI tables not built")
H = 3600
ASOF = 1_000_000_200          # a 5-minute boundary, far from the real data (cache keys never collide)


def _cat(category, first, precedes, preceded_by, multi_nodes, first_on, lines, entities, spread_links):
    """A synthetic candidate category with one same-node example (it led to a crash 8 min later)."""
    return {"category": category, "name": category.title(), "first_seen": first, "first_entity": f"n{first % 97}",
            "first_line": first // 7, "lines": lines, "entities": entities, "spread_links": spread_links,
            "precedes": precedes, "preceded_by": preceded_by, "score": 0, "why": [], "multi_nodes": multi_nodes,
            "first_on": first_on,
            "led": [{"entity": "n1", "from": category, "t_from": first, "line_from": 1, "to": "crash", "t_to": first + 480,
                     "line_to": 2}],
            "followed": []}


class FakeToolbox(Toolbox):
    """Real clip / cache / fence; synthetic data. `inc_start`: when the one incident starts (None: quiet)."""

    def __init__(self, inc_start=ASOF - 40 * 60, alarms=(), cfg=None):
        super().__init__("bgl", ASOF, 120, cfg)
        self.inc_start, self.alarms, self.calls = inc_start, list(alarms), []

    def _historical(self, lo, hi):
        self.calls.append(("get_historical_data", lo, hi))
        pts = [] if self.inc_start is None else [{"detector": "D0_error_ratio", "t": ASOF - 1800, "strength": 3.0}]
        runs = [{**p, "start": p["t"], "end": p["t"] + 300, "name": "D0", "bins": 1} for p in pts]
        s = {"start": lo, "end": hi, "hours": (hi - lo) / H, "lines": 1000, "error_lines": 100, "error_like_streams": 10,
             "nodes": 5, "top_categories": [], "anomalies": pts, "anomaly_runs_total": len(pts), "quiet_lead_in": True,
             "notes": []}
        return {"span": [lo, hi], "anomaly_runs": runs}, s

    def _graph(self, lo, hi):
        self.calls.append(("build_evidence_graph", lo, hi))
        incs = []
        if self.inc_start is not None:
            st = max(self.inc_start, lo)
            cats = [_cat("network", st, 20, 1, 30, 28, 500, 40, 39), _cat("crash", st + 480, 1, 20, 30, 2, 900, 35, 30)]
            incs.append({"key": "G1", "comp": 0, "main": True, "category": "crash", "name": "Crash", "title": "Crash on 40 nodes",
                         "start": st, "end": ASOF, "ongoing": True, "duration_min": (ASOF - st) / 60, "entities": 40,
                         "lines": 1400, "severity": 3, "category_lines": {"crash": 900, "network": 500},
                         "starts_at_region_edge": st < lo + 15 * 60, "categories": cats,
                         "candidates": ["network", "crash"], "precedence": [], "services": ["kernel"],
                         "dependencies": [], "locations": []})
        from app.agents.investigation.tools import graph_incident_summary
        full = {"span": [lo, hi], "groups_total": len(incs), "entities": 40 if incs else 0, "significant": len(incs),
                "active_significant": len(incs), "small_active": 0, "main": "G1" if incs else None, "incidents": incs}
        return full, {"start": lo, "end": hi, "groups": len(incs), "significant_incidents": len(incs),
                      "main_incident": full["main"], "incidents": [graph_incident_summary(i) for i in incs]}

    def _transformer(self, lo, hi):
        self.calls.append(("transformer_inference", lo, hi))
        e = np.arange(lo, hi + 1, 300, dtype=np.int64)
        a = np.array([any(s <= t <= s2 for s, s2 in self.alarms) for t in e], bool)
        sc = np.where(a, 0.9, 0.1)
        runs = alarm_runs(e, a, sc, 15 * 60)
        full = {"span": [lo, hi], "available": True, "e": e.tolist(), "score": sc.tolist(), "alarm": a.tolist(), "runs": runs}
        return full, {"start": lo, "end": hi, "available": True, "samples": int(e.size), "alarm_runs": runs,
                      "alarm_runs_total": len(runs), "max_score": float(sc.max()), "max_t": int(e[np.argmax(sc)])}


@pytest.fixture(autouse=True)
def _fresh_cache():
    cache_clear()
    yield
    cache_clear()


def _times(o, keys=("start", "end", "t", "first_seen", "max_t", "t_from", "t_to")):
    """Every time-like value in a nested result."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in keys and isinstance(v, (int, float)) and v > 1e8:
                yield v
            elif k in ("span", "region", "clipped_to", "window") and isinstance(v, list):
                yield from (x for x in v if isinstance(x, (int, float)))
            else:
                yield from _times(v, keys)
    elif isinstance(o, list):
        for v in o:
            yield from _times(v, keys)


# ---------------------------------------------------------------- synthetic
def test_clip_enforces_fence_and_lookback_cap():
    tb = FakeToolbox()
    lo, hi, notes = tb.clip(ASOF - 300 * H, ASOF + 5 * H)
    assert hi == ASOF and lo == ASOF - CONFIG["max_lookback_h"] * H and len(notes) == 2
    r = tb.call("get_historical_data", ASOF - 300 * H, ASOF + 5 * H)
    assert r["span"] == [lo, hi] and max(_times(r)) <= ASOF and min(_times(r)) >= lo


def test_routing_sends_tool_calls_to_tools_and_finish_to_ranking():
    assert route({"decision": {"finish": {"reason": "x"}}}) == "ranking"
    assert route({"decision": {"calls": [{"tool": "build_evidence_graph", "args": {"region": "R1"}}]}}) == "tools"
    # at the step limit the investigator finishes without asking the controller
    tb = FakeToolbox()

    class Boom:
        name = "boom"

        def decide(self, v):
            raise AssertionError("must not be asked at the step limit")
    st = {"step": CONFIG["max_steps"], "idle": 0, "regions": {"R1": {"start": ASOF - H, "end": ASOF, "anomalies": []}},
          "graphs": {}, "transformer": {}, "main_region": "R1"}
    out = investigator(st, {"configurable": {"toolbox": tb, "controller": Boom(), "cfg": CONFIG}})
    assert "finish" in out["decision"] and out["decision"]["decided_by"] == "limit"
    assert route(out) == "ranking"


class Repeater:
    name = "fake-llm"

    def decide(self, v):
        return call("get_historical_data", {"start": ASOF - 3 * H, "end": ASOF}, "look again")


def test_loop_bound_stops_at_step_limit_and_marks_cached():
    cfg = {**CONFIG, "idle_steps_stop": None}
    st = investigate("bgl", ASOF, controller=Repeater(), toolbox=FakeToolbox(cfg=cfg), cfg=cfg)
    assert st["step"] == cfg["max_steps"]
    calls = [r for r in st["trace"] if r["decided_by"] == "fake-llm"]
    assert len(calls) == cfg["max_steps"]
    assert all(r["cached"] and r["repeat"] for r in calls[1:]) and not calls[0]["repeat"]
    assert st["stop"]["step_limit_reached"] and st["report"]["investigation"]["step_limit_reached"]


def test_idle_steps_stop_a_repeating_controller_early():
    st = investigate("bgl", ASOF, controller=Repeater(), toolbox=FakeToolbox())
    assert st["step"] == 1 + CONFIG["idle_steps_stop"]
    assert "added nothing new" in st["stop"]["reason"]


def test_failing_controller_falls_back_to_rules_per_step():
    class Broken:
        name = "gemini"

        def decide(self, v):
            raise RuntimeError("quota")
    st = investigate("bgl", ASOF, controller=Broken(), toolbox=FakeToolbox())
    steps = [r for r in st["trace"] if r["decided_by"] not in ("intake", "ranking", "evidence")]
    assert steps and all(r["decided_by"] == "rule" and "gemini failed" in r["reason"] for r in steps)
    assert st["report"]["root_cause"]["category"] == "network"


def test_rule_controller_names_the_category_that_came_first_on_a_synthetic_incident():
    tb = FakeToolbox()
    st = investigate("bgl", ASOF, toolbox=tb)
    rep = st["report"]
    assert [r["tool"] for r in rep["trace"]] == ["get_historical_data", "build_evidence_graph", "transformer_inference",
                                                 "finish", "ranking", "evidence_selection"]
    assert [r["decided_by"] for r in rep["trace"]] == ["intake", "rule", "rule", "rule", "ranking", "evidence"]
    assert rep["root_cause"]["category"] == "network" and rep["confidence"]["level"] in ("High", "Medium", "Low")
    assert set(rep["root_cause"]["components"]) == {"precedence", "cross_node", "transformer", "support"}
    assert rep["supporting"] and rep["supporting"][0]["lines"] and rep["limitations"]
    assert any("rule-of-thumb" in x for x in rep["limitations"])
    assert max(_times(rep)) <= ASOF


def test_lookback_extends_when_incident_starts_at_region_edge():
    tb = FakeToolbox(inc_start=ASOF - 2 * H - 20 * 60)       # starts before the 2 h intake region
    st = investigate("bgl", ASOF, toolbox=tb)
    back = [r for r in st["trace"] if r["tool"] == "get_historical_data" and r["decided_by"] == "rule"]
    assert back and back[0]["args"]["end"] == ASOF - 2 * H
    R1 = st["regions"]["R1"]
    assert R1["start"] == ASOF - 4 * H and R1["end"] == ASOF          # merged into one region
    assert st["report"]["incident"]["start"] == ASOF - 2 * H - 20 * 60
    assert st["report"]["investigation"]["lookback_h"] == 4


def test_lookback_stops_at_the_cap():
    tb = FakeToolbox(inc_start=ASOF - 500 * H)                # always at the edge
    st = investigate("bgl", ASOF, toolbox=tb, cfg={**CONFIG, "max_steps": 200, "idle_steps_stop": None})
    assert st["regions"]["R1"]["start"] == ASOF - CONFIG["max_lookback_h"] * H
    assert "look-back cap" in st["stop"]["reason"]
    assert st["report"]["investigation"]["lookback_cap_reached"]
    assert any(c["kind"] == "edge" for c in st["report"]["contradicting"])


def test_quiet_window_gives_insufficient_evidence():
    st = investigate("bgl", ASOF, toolbox=FakeToolbox(inc_start=None))
    rep = st["report"]
    assert rep["root_cause"] is None and rep["confidence"]["level"] == "Insufficient evidence"
    assert rep["investigation"]["open_questions"] and not rep["supporting"]


def test_winner_without_transformer_is_reported_but_changes_nothing():
    """Network came first (precedence 0.75 vs 0.25); only storage has a transformer alarm at its first appearance.
    With the transformer: storage 0.6125 > network 0.5875, so storage is named. Without it: network 0.734 > storage
    0.516. That is reported as one contradicting item; the ranking and the confidence follow the full score."""
    t0 = ASOF - 5 * H
    net = _cat("network", t0, 5, 5, 10, 5, 100, 10, 5)
    sto = _cat("storage", t0 + 2 * H, 5, 5, 10, 5, 100, 10, 5)
    runs = [{"start": t0 + 2 * H, "end": t0 + 2 * H + 600, "max_score": 0.9, "max_t": t0 + 2 * H, "samples": 3,
             "open_start": False}]
    r = RK.rank([net, sto], runs)
    top, second = r["ranking"]
    assert (top["category"], second["category"]) == ("storage", "network")
    assert top["score"] == pytest.approx(0.6125) and second["score"] == pytest.approx(0.5875)
    assert r["without_transformer"] == ["network", "storage"] and r["winner_differs_without_transformer"]
    assert r["top_without_transformer"]["score"] == pytest.approx(0.734375, abs=1e-4)
    sup, con, strong = RP.select_evidence(top, r, {"starts_at_region_edge": False}, runs, "node")
    assert con[0]["kind"] == "transformer_dependence" and "network" in con[0]["text"].lower()
    assert "transformer" not in " ".join(strong)
    assert RP.confidence(top, second, strong)["level"] == "Low"     # 0.6125 with a 0.025 margin: Low by the table
    assert RP.confidence({"score": 0.9}, {"score": 0.1}, [])["level"] == "High"


def test_ranking_gives_the_documented_scores_and_order():
    t0 = ASOF - 3 * H
    lead = _cat("network", t0, 10, 0, 10, 10, 1000, 50, 49)
    late = _cat("crash", t0 + 600, 0, 10, 10, 0, 1000, 50, 49)
    runs = [{"start": t0 - 600, "end": t0 + 300, "max_score": 0.9, "max_t": t0, "samples": 4, "open_start": False}]
    r = RK.rank([late, lead], runs)
    top, second = r["ranking"]
    assert top["category"] == "network"
    assert top["components"] == {"precedence": 1.0, "cross_node": 1.0, "transformer": 1.0, "support": 1.0}
    assert top["score"] == 1.0
    # crash: not first, never came before, never first on a node; alarm began 20 min before it (outside -15 min) and
    # was over by then -> transformer 0
    assert second["components"]["precedence"] == 0.0 and second["components"]["cross_node"] == 0.0
    assert second["components"]["transformer"] == 0.0
    assert second["score"] == pytest.approx(0.20)
    # missing transformer scores: component dropped, the other three weights renormalised
    r2 = RK.rank([late, lead], None)
    assert not r2["transformer_used"] and set(r2["weights"]) == {"precedence", "cross_node", "support"}
    assert sum(r2["weights"].values()) == pytest.approx(1.0)
    assert r2["ranking"][1]["score"] == pytest.approx(0.20 / 0.80)
    # shrinkage toward 0.5 with few observations
    assert RK.shrink(1.0, 2) == pytest.approx(0.7) and RK.shrink(None, 0) == 0.5 and RK.shrink(0.0, 5) == 0.0


def test_transformer_component_counts_alarms_from_15_min_before_to_60_min_after():
    fs = ASOF - 2 * H
    run = lambda s, e: [{"start": s, "end": e}]  # noqa: E731
    assert RK.transformer_component(fs, run(fs - 10 * 60, fs)) == 1.0
    assert RK.transformer_component(fs, run(fs + 59 * 60, fs + 70 * 60)) == 1.0
    assert RK.transformer_component(fs, run(fs - 60 * 60, fs + 5 * 60)) == 0.5
    assert RK.transformer_component(fs, run(fs - 120 * 60, fs - 100 * 60)) == 0.0
    assert RK.transformer_component(fs, []) == 0.0


def test_confidence_follows_the_plan_table():
    top = {"score": 0.8}
    assert RP.confidence(top, {"score": 0.5}, [])["level"] == "High"
    assert RP.confidence(top, {"score": 0.5}, ["edge"])["level"] == "Medium"
    assert RP.confidence({"score": 0.55}, {"score": 0.52}, [])["level"] == "Low"
    assert RP.confidence({"score": 0.3}, None, [])["level"] == "Insufficient evidence"
    assert RP.confidence(None, None, [])["level"] == "Insufficient evidence"


def test_uncovered_returns_the_first_part_of_a_span_not_read_yet():
    assert uncovered([], 0, 10) == (0, 10)
    assert uncovered([(0, 10)], 0, 10) is None
    assert uncovered([(5, 10)], 0, 10) == (0, 5)
    assert uncovered([(0, 4), (6, 10)], 0, 10) == (4, 6)


def test_controller_sees_no_raw_log_text():
    tb = FakeToolbox()
    seen = []

    class Spy(RuleController):
        def decide(self, v):
            seen.append(v)
            return super().decide(v)
    investigate("bgl", ASOF, controller=Spy(), toolbox=tb)
    assert seen and all("template" not in str(v) and "text" not in str(v) for v in seen)


# ---------------------------------------------------------------- language-model investigator (mocked client)
@pytest.fixture(autouse=True)
def _no_real_language_model(monkeypatch):
    """No test reaches a real provider: keys are hidden and a developer's .env is not read."""
    for name in llm.SETTINGS:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(llm, "_env_loaded", True)
    monkeypatch.setattr(llm, "_calls_made", 0)


def _tool(name, **args):
    return {"id": None, "name": name, "arguments": args}


class ScriptedModel:
    """Stands in for app.llm.complete: answers from a script (the last answer repeats) and keeps every prompt."""

    def __init__(self, *answers, error=None):
        self.answers, self.error, self.prompts = list(answers), error, []

    def __call__(self, messages, tools=None, want_json=False, timeout_s=15):
        self.prompts.append(messages)
        if self.error:
            raise self.error
        calls = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return {"text": "", "tool_calls": calls, "provider": "groq", "model": "scripted"}


def test_language_model_drives_the_steps_and_the_trace_says_groq(monkeypatch):
    model = ScriptedModel([_tool("build_evidence_graph", region="R1", reason="graph first")],
                          [_tool("transformer_inference", start=ASOF - 2 * H, end=ASOF, reason="check the transformer")],
                          [_tool("finish", reason="quiet lead-in and no alarm", open_questions=[])])
    monkeypatch.setattr(llm, "complete", model)
    st = investigate("bgl", ASOF, controller=LLMController(), toolbox=FakeToolbox())
    steps = [r for r in st["trace"] if r["decided_by"] not in ("intake", "ranking", "evidence")]
    assert [r["tool"] for r in steps] == ["build_evidence_graph", "transformer_inference", "finish"]
    assert all(r["decided_by"] == "groq" for r in steps) and steps[0]["reason"] == "graph first"
    assert st["report"]["investigation"]["decided_by"] == ["groq"]
    assert st["report"]["root_cause"]["category"] == "network" and len(model.prompts) == 3


def test_language_model_failure_hands_every_step_to_the_rule_controller(monkeypatch):
    model = ScriptedModel(error=llm.LLMUnavailable("timeout"))
    monkeypatch.setattr(llm, "complete", model)
    st = investigate("bgl", ASOF, controller=LLMController(), toolbox=FakeToolbox())
    steps = [r for r in st["trace"] if r["decided_by"] not in ("intake", "ranking", "evidence")]
    assert steps and all(r["decided_by"] == "rule" for r in steps)
    assert "failed (LLMUnavailable: timeout)" in steps[0]["reason"] and len(model.prompts) == 1
    assert st["report"]["root_cause"]["category"] == "network"


def test_language_model_repeating_one_call_stops_at_the_step_limit(monkeypatch):
    monkeypatch.setattr(llm, "complete", ScriptedModel([_tool("get_historical_data", start=ASOF - 3 * H, end=ASOF)]))
    cfg = {**CONFIG, "idle_steps_stop": None}
    st = investigate("bgl", ASOF, controller=LLMController(cfg), toolbox=FakeToolbox(cfg=cfg), cfg=cfg)
    calls = [r for r in st["trace"] if r["decided_by"] == "groq"]
    assert st["step"] == cfg["max_steps"] and len(calls) == cfg["max_steps"]
    assert all(r["cached"] and r["repeat"] for r in calls[1:]) and st["stop"]["step_limit_reached"]


def test_language_model_prompt_is_compact_and_holds_no_raw_log_text(monkeypatch):
    model = ScriptedModel([_tool("build_evidence_graph", region="R1")], [_tool("finish", reason="done")])
    monkeypatch.setattr(llm, "complete", model)
    investigate("bgl", ASOF, controller=LLMController(), toolbox=FakeToolbox())
    for messages in model.prompts:
        state = messages[1]["content"]
        assert "template" not in state and '"text"' not in state and "raw" not in state
        assert len(state) < 16_000          # about 4k tokens: the plan's 2-4k per step


def test_no_key_means_the_rule_controller(monkeypatch):
    assert isinstance(default_controller(), RuleController)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    chosen = default_controller()
    assert isinstance(chosen, LLMController) and chosen.name == "groq"


def test_model_answers_become_decisions():
    finish = decision_from_reply({"tool_calls": [_tool("get_historical_data", start=1, end=2), _tool("finish", reason="x")]})
    assert finish["finish"]["reason"] == "x"
    calls = decision_from_reply({"tool_calls": [_tool("get_historical_data", start=1, end=2, reason="earlier")] * 3})
    assert len(calls["calls"]) == 2 and calls["calls"][0]["args"] == {"start": 1, "end": 2}
    with pytest.raises(InvalidDecision):
        decision_from_reply({"tool_calls": [], "text": "I think it is the network"})


# ---------------------------------------------------------------- real tables (BGL)
def _demo_t():
    """Replay time just after the first BGL incident in reports/demo_cases.json (only its end time is used)."""
    import json
    from lp2 import common as C
    d = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]
    inc = next(c["incident"] for c in d["cases"] if c.get("incident"))
    return -(-inc["end"] // 300) * 300


@need_ui
def test_no_tool_returns_data_after_the_replay_time_on_real_bgl_tables():
    t = _demo_t()
    tb = Toolbox("bgl", t)
    for tool in ("get_historical_data", "build_evidence_graph", "transformer_inference"):
        r = tb.call(tool, t - 400 * H, t + 24 * H)
        assert r["span"] == [t - CONFIG["max_lookback_h"] * H, t]
        ts = list(_times(r["full"])) + list(_times(r["summary"]))
        assert ts and max(ts) <= t, tool
        if tool == "transformer_inference" and r["full"]["available"]:
            assert max(r["full"]["e"]) <= t and min(r["full"]["e"]) >= t - CONFIG["max_lookback_h"] * H
    S = tb.get("get_historical_data", t - CONFIG["max_lookback_h"] * H, t)["full"]["streams"]
    assert max(S["end"]) <= t and max(S["start"]) < t
    # the whole investigation, report included, stays before the replay time
    st = investigate("bgl", t)
    assert max(_times(st["report"])) <= t


@need_ui
def test_rule_controller_reports_a_root_cause_on_the_bgl_demo_case():
    from app.agents.base import Ctx
    from app.agents.investigation import run
    t = _demo_t()
    res = run(Ctx("bgl", t))
    assert res["status"] == "ok" and "investigation_error" not in res["output"]
    rep = res["output"]["report"]
    assert rep["root_cause"] is not None and rep["confidence"]["level"] in ("High", "Medium", "Low")
    assert rep["supporting"] and rep["limitations"] and rep["trace"] and rep["incident"]
    assert [r["decided_by"] for r in rep["trace"]][:1] == ["intake"] and {"ranking", "evidence"} <= {r["decided_by"] for r in rep["trace"]}
    assert all(r["decided_by"] != "gemini" for r in rep["trace"])
    assert max(_times(rep)) <= t
    main = res["output"]["incidents"][0]
    assert main["main"] and main["root_cause"]["category"] == rep["root_cause"]["category"]


@need_ui
def test_agent_pipeline_end_to_end_bgl():
    """test_agent_pipeline_end_to_end on the BGL demo case: the investigation is the correlation node and the
    Prediction and Recommendation agents still run on its output."""
    from app.agents.base import Ctx
    from app.agents.pipeline import run_agent, run_pipeline
    t = _demo_t()
    P = run_pipeline(Ctx("bgl", t))
    assert [s["agent"] for s in P["steps"]] == ["correlation", "prediction", "recommendation", "coordinator"]
    corr, pred, rec = P["correlation"], P["prediction"], P["recommendation"]
    assert all(x["status"] == "ok" and x["trace"] for x in (corr, pred, rec))
    assert "report" in corr["output"] and "investigation_error" not in corr["output"]
    assert all(i["start"] < t and i["end"] <= t for i in corr["output"]["incidents"])
    assert corr["output"]["incidents"][0]["root_cause"] is not None
    assert pred["output"]["at"] <= t and pred["output"]["tier"] in ("High", "Medium", "Low")
    acts = rec["output"]["actions"]
    assert acts and all(a["next_action"] and a["confidence"]["level"] and a["impact"]["level"] for a in acts)
    rc = corr["output"]["incidents"][0]["root_cause"]["category"]
    assert any(a["category"] == rc and a["boosted"] for a in acts) or not any(a["category"] == rc for a in acts)
    assert run_agent("recommendation", Ctx("bgl", t))["status"] == "ok"
    assert run_agent("correlation", Ctx("bgl", t))["output"]["report"]["root_cause"] is not None


@need_ui
def test_quiet_real_window_names_no_root_cause():
    """Scan BGL for a 2 h window with no error-like stream and no anomaly; it must name nothing."""
    from app import store
    lo, hi = store.data_range("bgl")
    for t in range(hi - 3 * 86400, lo, -6 * H):
        t = t // 300 * 300
        s = Toolbox("bgl", t).call("get_historical_data", t - 2 * H, t)["summary"]
        if s["anomalies"] or s["error_like_streams"]:
            continue
        st = investigate("bgl", t)
        assert st["report"]["root_cause"] is None
        assert st["report"]["confidence"]["level"] == "Insufficient evidence"
        return
    pytest.skip("no quiet window found")


@need_ui
def test_investigation_failure_falls_back_to_original_agent(monkeypatch):
    from app.agents import investigation as I
    from app.agents.base import Ctx

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(I, "investigate", boom)
    res = I.run(Ctx("bgl", _demo_t()))
    assert res["status"] == "ok" and res["trace"][0]["decided_by"] == "fallback"
    assert "synthetic failure" in res["output"]["investigation_error"] and "incidents" in res["output"]


def _latest_demo_t():
    """One hour after the onset of the latest BGL incident in reports/demo_cases.json, on a 5-minute boundary."""
    import json
    from lp2 import common as C
    cases = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    onset = max(c["incident"]["onset"] for c in cases if c.get("incident"))
    return (onset + H) // 300 * 300


@need_ui
def test_lookback_on_a_real_case_finds_a_precursor_candidate():
    """Plan section 11: the main incident starts at the edge of the 2 h intake, the rule controller looks further
    back, and an incident found only there becomes a precursor candidate in the ranking."""
    t = _latest_demo_t()
    intake_start = t - CONFIG["intake_h"] * H
    st = investigate("bgl", t)
    rule_steps = [r for r in st["trace"] if r["decided_by"] == "rule"]
    first_graph = next(r for r in rule_steps if r["tool"] == "build_evidence_graph")
    assert "at the region edge" in first_graph["summary"]
    assert any(r["tool"] == "get_historical_data" and r["args"]["end"] <= intake_start for r in rule_steps)
    assert st["regions"][st["main_region"]]["start"] < intake_start
    rep = st["report"]
    candidates = [rep["root_cause"]] + rep["alternatives"] if rep["root_cause"] else rep["alternatives"]
    precursors = [c for c in candidates if c["precursor_incident"]]
    assert precursors and any(c["first_seen"] < intake_start for c in precursors)
    assert all(c["first_seen"] <= t for c in candidates)
