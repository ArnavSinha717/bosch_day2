"""Advisor: answers cite only evidence from before the replay time, every citation resolves, the checker rejects
unbacked claims, out-of-scope questions get the fixed honest answer, and the route works without a model key."""
import json

import pytest

from lp2 import common as C
from lp2.uidata import UI

need_ui = pytest.mark.skipif(not (UI / "bgl_replay_H120.parquet").exists(), reason="UI tables not built")
BIN = 300
QUESTIONS = ["What's with your logs?", "Is this a normal spike?", "Why was this rejected?", "Why did this happen?",
             "Why is risk high?", "What happens next?", "What should I do first?", "Has this happened before?",
             "How reliable is this?", "Why is CPU high?", "Restart the node"]


def _demo_moments() -> dict[str, int]:
    """Replay times from reports/demo_cases.json: a warned incident just after onset and 1 h before, the missed
    incident 1 h before, and the false alarm."""
    cases = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    warned = next(c for c in cases if c["kind"] == "warned")
    missed = next(c for c in cases if c["kind"] == "missed")
    false_alarm = next(c for c in cases if c["kind"] == "false_alarm")
    return {"warned_after_onset": (warned["incident"]["onset"] // BIN + 2) * BIN,
            "warned_1h_before": warned["card_1h_before"]["at"],
            "missed_1h_before": missed["card_1h_before"]["at"],
            "false_alarm": false_alarm["at"]}


@pytest.fixture(scope="module")
def answers():
    from app.advisor.graph import ask
    return [(asof, ask("bgl", asof, question)) for asof in _demo_moments().values() for question in QUESTIONS]


@need_ui
def test_no_answer_cites_anything_after_the_replay_time(answers):
    for asof, answer in answers:
        for item in answer["evidence"].values():
            assert item["time"] is None or item["time"] <= asof, (answer["question"], item["id"])


@need_ui
def test_every_cited_id_resolves_to_the_case_file_a_tool_or_a_passage(answers):
    from app.advisor import index
    from app.advisor.casefile import case_file
    for asof, answer in answers:
        case = case_file("bgl", asof)
        for item_id in answer["cited"]:
            assert item_id in answer["evidence"]
            assert item_id in case["items"] or item_id in ("CMP", "SIM", "LOG") or index.by_id(item_id), item_id


@need_ui
def test_every_answer_has_the_answer_shape_and_passes_the_checker(answers):
    keys = {"answer", "cited", "next_step", "actions", "confidence", "limits", "suggestions", "decided_by",
            "checked", "trace"}
    for _, answer in answers:
        assert keys <= set(answer)
        assert answer["checked"]["passed"], (answer["question"], answer["checked"]["failures"])
        assert 1 <= len(answer["sentences"]) <= 5
        assert answer["decided_by"] == "rules"


@need_ui
def test_summary_names_anomalies_incident_root_cause_risk_and_top_card():
    from app.advisor.graph import ask
    answer = ask("bgl", _demo_moments()["warned_after_onset"], "What's with your logs?")
    assert answer["intent"] == "summary"
    assert {"A", "I1", "RC", "R120", "C1"} <= set(answer["cited"])


@need_ui
def test_out_of_scope_questions_get_the_fixed_honest_answer():
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    for question in ("Why is CPU high?", "Restart the node", "What is the response time?"):
        answer = ask("bgl", asof, question)
        assert answer["intent"] == "out_of_scope", question
        assert {"D:limits#1", "D:limits#2"} <= set(answer["cited"])
        assert "never restarts" in answer["answer"]
        assert answer["actions"] == []


@need_ui
def test_a_past_incident_that_ends_after_the_replay_time_is_never_retrieved():
    from app.advisor import index
    rows = [p for p in index.passages() if p["collection"] == "past_incidents" and p["id"].startswith("H:")]
    incident = max(rows, key=lambda p: p["end"])
    query = incident["text"]
    during = index.retrieve(query, ["past_incidents"], asof=incident["end"])
    after = index.retrieve(query, ["past_incidents"], asof=incident["end"] + BIN)
    assert incident["id"] not in {p["id"] for p in during}
    assert all(p["end"] < incident["end"] for p in during)
    assert incident["id"] in {p["id"] for p in after}


@need_ui
def test_similar_incidents_only_counts_incidents_that_ended_before():
    from app.advisor.tools import similar_incidents
    asof = _demo_moments()["warned_after_onset"]
    result = similar_incidents("bgl", "network_comm", asof)
    assert result["count"] > 0
    assert all(row["end"] < asof for row in result["latest"])


def _checked_case():
    from app.advisor.casefile import case_file
    from app.advisor.checker import check
    case = case_file("bgl", _demo_moments()["warned_after_onset"])
    return case, lambda draft: check(draft, case["items"], case["context"]["asof"])


@need_ui
def test_checker_fails_an_unknown_id():
    _, check = _checked_case()
    result = check({"sentences": [{"text": "Something happened.", "cite": ["Z9"]}], "actions": []})
    assert not result["passed"]
    assert any("unknown ID Z9" in f for f in result["failures"])


@need_ui
def test_checker_fails_a_number_that_is_not_in_the_cited_evidence():
    case, check = _checked_case()
    entities = case["items"]["I1"]["facts"]["entities"]
    good = check({"sentences": [{"text": f"The incident spans {entities} midplanes.", "cite": ["I1"]}], "actions": []})
    bad = check({"sentences": [{"text": f"The incident spans {entities + 7} midplanes.", "cite": ["I1"]}],
                 "actions": []})
    assert good["passed"]
    assert not bad["passed"]
    assert any(str(entities + 7) in f for f in bad["failures"])


@need_ui
def test_checker_fails_an_action_that_is_not_on_a_card():
    case, check = _checked_case()
    on_card = case["items"]["C1"]["facts"]["actions"][0]
    good = check({"sentences": [{"text": "See the first card.", "cite": ["C1"]}],
                  "actions": [{"text": on_card, "card": "C1"}]})
    bad = check({"sentences": [{"text": "See the first card.", "cite": ["C1"]}],
                 "actions": [{"text": "Reboot every midplane now", "card": "C1"}]})
    assert good["passed"]
    assert not bad["passed"]


@need_ui
def test_checker_fails_a_fact_with_no_citation_and_a_date_after_the_replay_time():
    case, check = _checked_case()
    node = case["items"]["RC"]["facts"]["first_entity"]
    uncited = check({"sentences": [{"text": f"It started on {node}.", "cite": []}], "actions": []})
    future = check({"sentences": [{"text": "It ends at 2005-12-31 23:00.", "cite": ["I1"]}], "actions": []})
    assert not uncited["passed"]
    assert not future["passed"]


@need_ui
def test_checker_fails_a_root_cause_stated_as_proven():
    _, check = _checked_case()
    proven = check({"sentences": [{"text": "The incident was caused by network errors.", "cite": ["RC"]}],
                    "actions": []})
    hedged = check({"sentences": [{"text": "The incident was likely caused by network errors.", "cite": ["RC"]}],
                    "actions": []})
    assert not proven["passed"]
    assert hedged["passed"]


@need_ui
def test_checker_fails_an_answer_that_leaves_out_a_required_id():
    from app.advisor.casefile import case_file
    from app.advisor.checker import check
    case = case_file("bgl", _demo_moments()["warned_after_onset"])
    draft = {"sentences": [{"text": "Something happened.", "cite": ["A"]}], "actions": []}
    without_requirement = check(draft, case["items"], case["context"]["asof"])
    with_requirement = check(draft, case["items"], case["context"]["asof"], ("C1",))
    assert without_requirement["passed"]
    assert not with_requirement["passed"] and with_requirement["missing_required"] == ["C1"]


@need_ui
def test_suggestions_come_from_the_case_file():
    from app.advisor.graph import suggest
    out = suggest("bgl", _demo_moments()["warned_after_onset"])
    assert 3 <= len(out["suggestions"]) <= 5
    assert out["suggestions"][0]["question"] == "What's with your logs?"


@need_ui
def test_advisor_routes_work_with_no_model_key(monkeypatch):
    from fastapi.testclient import TestClient

    from app.server import app
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    client = TestClient(app)
    asof = _demo_moments()["warned_after_onset"]
    question = {"system": "bgl", "asof": asof, "question": "Why did this happen?", "live": True}
    answer = client.get("/api/advisor/ask", params=question)
    assert answer.status_code == 200
    assert answer.json()["decided_by"] == "rules" and answer.json()["checked"]["passed"]
    assert client.get("/api/advisor/suggest", params={"system": "bgl", "asof": asof}).status_code == 200
    too_long = {"system": "bgl", "asof": asof, "question": "x" * 301}
    assert client.get("/api/advisor/ask", params=too_long).status_code == 422
    other = {"system": "thunderbird", "asof": asof, "question": "hi"}
    assert client.get("/api/advisor/ask", params=other).status_code == 404
    assert "advisor" in [a["id"] for a in client.get("/api/agents").json()["agents"]]


def test_bm25_ranks_the_passage_that_shares_rare_words_first():
    from app.advisor.search import Bm25
    index = Bm25(["memory parity error corrected", "network link failure", "network errors and memory errors"])
    scores = index.scores("link failure")
    assert scores.index(max(scores)) == 1
    assert index.scores("unrelated words") == [0.0, 0.0, 0.0]


def test_routing_rules_pick_the_brief_intents():
    from app.advisor.intents import classify
    expected = {"What's with your logs?": "summary", "Is this a normal spike?": "is_normal",
                "Why was this rejected?": "is_normal", "Why did this happen?": "why", "Why is risk high?": "why",
                "What happens next?": "what_next", "How long do we have?": "what_next",
                "What should I do first?": "what_to_do", "Has this happened before?": "seen_before",
                "How reliable is this?": "how_sure", "What would change this conclusion?": "how_sure",
                "Why is CPU high?": "out_of_scope", "Restart the node": "out_of_scope"}
    for question, intent in expected.items():
        assert classify(question)[0] == intent, question


# ------------------------------------------------------------------ the language-model path, with a mocked client
class FakeModel:
    """Stands in for app.llm: returns the given replies in order and records every prompt."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, messages, tools=None, want_json=False, timeout_s=15):
        self.prompts.append("\n".join(m["content"] for m in messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"text": json.dumps(reply), "tool_calls": [], "provider": "fake", "model": "fake"}


@pytest.fixture
def fake_model(monkeypatch):
    from app import llm
    from app.advisor import model

    def install(replies):
        fake = FakeModel(replies)
        monkeypatch.setattr(llm, "available", lambda: True)
        monkeypatch.setattr(llm, "complete", fake.complete)
        monkeypatch.setattr(model, "_cache", model._Cache(model.CACHE_SIZE))
        return fake
    return install


def _grounded_reply(asof):
    from app.advisor.casefile import case_file
    case = case_file("bgl", asof)
    entities = case["items"]["I1"]["facts"]["entities"]
    sentences = [{"text": f"The main incident spans {entities} midplanes.", "cite": ["I1"]},
                 {"text": "The first recommendation card applies.", "cite": ["C1"]}]
    return case, {"sentences": sentences,
                  "actions": [{"text": case["items"]["C1"]["facts"]["actions"][0], "card": "C1"}]}


@need_ui
def test_a_checked_model_answer_is_shown_and_marked_as_written_by_the_model(fake_model):
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    case, compose = _grounded_reply(asof)
    fake_model([{"intent": "what_to_do", "target": "C1"}, compose])
    answer = ask("bgl", asof, "What do you suggest?")
    assert (answer["route_by"], answer["decided_by"], answer["model_attempts"]) == ("model", "model", 1)
    assert answer["checked"]["passed"]
    assert answer["actions"][0]["card"] == "C1"
    assert answer["actions"][0]["needs_approval"] == case["items"]["C1"]["facts"]["needs_approval"][0]


@need_ui
def test_a_model_answer_that_fails_the_checker_is_retried_once_with_the_failures(fake_model):
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    _, good = _grounded_reply(asof)
    invented = {"sentences": [{"text": "The incident spans 999 midplanes.", "cite": ["I1"]}], "actions": []}
    fake = fake_model([{"intent": "why", "target": "RC"}, invented, good])
    answer = ask("bgl", asof, "Give me the picture")
    assert (answer["decided_by"], answer["model_attempts"]) == ("model", 2)
    assert "999" in fake.prompts[-1]          # the retry prompt carries the checker's failure


@need_ui
def test_two_failed_model_answers_fall_back_to_the_checked_template(fake_model):
    from app.advisor.graph import ask
    invented = {"sentences": [{"text": "Node R99-M9 failed.", "cite": ["Z1"]}], "actions": []}
    fake_model([{"intent": "why", "target": "RC"}, invented, invented])
    answer = ask("bgl", _demo_moments()["warned_after_onset"], "Give me the picture")
    assert answer["decided_by"] == "rules" and answer["model_attempts"] == 2
    assert answer["checked"]["passed"]
    assert "fallback" in [step["step"] for step in answer["trace"]]


@need_ui
def test_a_model_error_answers_through_the_rules_and_says_so(fake_model):
    from app import llm
    from app.advisor.graph import ask
    fake_model([llm.LLMUnavailable("timeout"), llm.LLMUnavailable("provider answered HTTP 429: account org_x")])
    answer = ask("bgl", _demo_moments()["warned_after_onset"], "Anything I should worry about?")
    assert (answer["route_by"], answer["decided_by"]) == ("rules", "rules")
    assert answer["checked"]["passed"]
    assert any("model failed: provider answered HTTP 429" in step["result"] for step in answer["trace"])
    assert all("org_x" not in step["result"] for step in answer["trace"])


@need_ui
def test_a_model_summary_without_the_top_card_is_replaced_by_the_template(fake_model):
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    no_card = {"sentences": [{"text": "There is an incident.", "cite": ["I1"]}], "actions": []}
    fake = fake_model([no_card])
    answer = ask("bgl", asof, "What's with your logs?")
    assert (answer["decided_by"], answer["model_attempts"]) == ("rules", 1)
    assert "C1" in answer["cited"] and answer["checked"]["passed"]
    assert len(fake.prompts) == 1       # no retry: the template is used at once


@need_ui
def test_the_model_never_overrules_a_keyword_rule(fake_model):
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    _, compose = _grounded_reply(asof)
    fake = fake_model([compose])
    answer = ask("bgl", asof, "What's with your logs?")
    assert (answer["intent"], answer["route_by"], answer["decided_by"]) == ("summary", "rules", "model")
    assert len(fake.prompts) == 1


@need_ui
def test_out_of_scope_questions_never_reach_the_model(fake_model):
    from app.advisor.graph import ask
    fake = fake_model([])
    answer = ask("bgl", _demo_moments()["warned_after_onset"], "Why is CPU high?")
    assert answer["intent"] == "out_of_scope" and answer["decided_by"] == "rules"
    assert fake.prompts == []


@need_ui
def test_no_raw_log_text_goes_into_a_prompt(fake_model):
    from app import store
    from app.advisor.casefile import case_file
    from app.advisor.graph import ask
    asof = _demo_moments()["warned_after_onset"]
    _, compose = _grounded_reply(asof)
    fake = fake_model([{"intent": "why", "target": "RC"}, compose])
    ask("bgl", asof, "Tell me about the network")
    line_ids = [item_id for item_id in case_file("bgl", asof)["items"] if item_id.startswith("L:")]
    assert line_ids and len(fake.prompts) == 2
    for item_id in line_ids:
        raw = store.raw_line("bgl", int(item_id[2:]), False)["text"]
        message = raw.split(" RAS ", 1)[-1]     # the message part, after the header fields
        assert all(message not in prompt for prompt in fake.prompts), item_id


@need_ui
def test_a_precomputed_answer_is_served_and_marked_unless_live_is_asked(monkeypatch):
    from fastapi.testclient import TestClient

    from app.advisor import precompute
    from app.server import app
    asof = _demo_moments()["warned_after_onset"]
    stored = {precompute.key("bgl", asof, 120, "What's with your logs?"): {"answer": "stored", "decided_by": "model"}}
    monkeypatch.setattr(precompute, "stored", lambda: stored)
    client = TestClient(app)
    params = {"system": "bgl", "asof": asof, "question": "what's with  your logs?"}
    served = client.get("/api/advisor/ask", params=params).json()
    live = client.get("/api/advisor/ask", params={**params, "live": True}).json()
    assert served == {"answer": "stored", "decided_by": "model", "precomputed": True}
    assert live["decided_by"] == "rules" and "precomputed" not in live


@need_ui
def test_an_ask_why_time_focus_picks_the_anomaly_that_covers_that_time():
    from app.advisor.casefile import case_file
    from app.advisor.graph import ask
    from app.advisor.intents import resolve_focus
    asof = _demo_moments()["warned_after_onset"]
    case = case_file("bgl", asof)
    first = case["items"]["A1"]["facts"]
    assert resolve_focus(f"t:{first['start']}", case) == "A1"
    assert resolve_focus("t:1", case) is None
    assert resolve_focus("RC", case) == "RC"
    answer = ask("bgl", asof, "Is this a normal spike?", focus=f"t:{first['start']}")
    assert answer["target"] == "A1" and "A1" in answer["cited"]


def test_the_catalog_lists_all_six_agents():
    from fastapi.testclient import TestClient

    from app.server import app
    ids = [agent["id"] for agent in TestClient(app).get("/api/agents").json()["agents"]]
    assert ids == ["detector", "skeptic", "correlation", "prediction", "recommendation", "advisor"]
