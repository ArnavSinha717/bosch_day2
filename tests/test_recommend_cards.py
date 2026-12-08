"""Recommendation cards (app/recommend): the playbook file follows its rules, the matcher keeps an issue in its own
category and falls back only across categories, every card has every field, its actions come only from the
playbook, its wording follows the act / monitor rule, and nothing on it is dated after asof."""
import json
import re

import numpy as np
import pytest
import yaml

from app.recommend import card as card_builder
from app.recommend import match as matcher
from lp2.playbook import ACTIONS
from lp2.uidata import UI

need_bgl = pytest.mark.skipif(not (UI / "bgl_replay_H120.parquet").exists(), reason="BGL UI tables not built")
STATE_CHANGING = re.compile(r"\b(drain|restart|isolate|fail(?:\s+\w+)?\s+over|failover|reroute)\b", re.I)
TEAM_IDS = {"memory-ecc-rising", "io-filesystem-repeated", "node-timeouts-network-retries", "kernel-cpu-errors"}


def _playbook_actions() -> set[tuple[str, str, str, bool]]:
    document = yaml.safe_load(matcher.PLAYBOOK_YAML.read_text(encoding="utf-8"))
    return {(item["id"], step["text"], step["tier"], bool(step["needs_approval"]))
            for item in document["entries"] for step in item["actions"]}


def _times(value, out=None) -> list[float]:
    """Every epoch-like number on a card (line numbers, counts and scores are far below 1e9)."""
    out = [] if out is None else out
    if isinstance(value, dict):
        for item in value.values():
            _times(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _times(item, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 1e9:
        out.append(value)
    return out


def _expected_verb(card: dict) -> str:
    observed = "observed" in card["sources"]
    confidence = card["confidence"] or {}
    reliable = confidence.get("kind") == "forecast" and (confidence.get("hit_rate") or 0) >= card_builder.ACT_HIT_RATE
    return "act" if observed or reliable else "monitor and verify"


# ------------------------------------------------------------------ playbook file
def test_playbook_entries_have_every_field_and_follow_the_tier_and_approval_rules():
    items = matcher.entries()
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    assert {item["category"] for item in items} >= set(ACTIONS)               # one entry per ACTIONS category
    assert TEAM_IDS <= set(ids)
    assert {item["id"] for item in items if item["origin"] == "team"} == TEAM_IDS
    for item in items:
        assert {"id", "origin", "pattern", "category", "component", "effort", "checks", "recovery_estimate",
                "reviewed", "actions"} <= set(item), item["id"]
        assert item["effort"] in ("low", "medium", "high") and item["reviewed"] is False and item["actions"]
        assert not re.search(r"\d", item["recovery_estimate"]), "recovery estimates must not invent numbers"
        for step in item["actions"]:
            assert step["tier"] in ("immediate", "investigate", "scheduled")
            if STATE_CHANGING.search(step["text"]):
                assert step["needs_approval"] is True, (item["id"], step["text"])
            if step["needs_approval"]:
                assert step["tier"] != "immediate", (item["id"], step["text"])
    fallback = matcher.entry(matcher.FALLBACK_ID)
    assert all(step["tier"] == "investigate" and not step["needs_approval"] for step in fallback["actions"])


def test_playbook_file_is_what_the_generator_writes():
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_playbook", matcher.PLAYBOOK_DIR.parent / "scripts" / "make_playbook.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert yaml.safe_load(matcher.PLAYBOOK_YAML.read_text(encoding="utf-8")) == generator.build()


def test_every_playbook_pattern_has_an_up_to_date_embedding():
    vectors = matcher.pattern_vectors()
    assert set(vectors) == {item["id"] for item in matcher.entries()}
    assert all(abs(float(np.linalg.norm(vector)) - 1) < 1e-3 for vector in vectors.values())


# ------------------------------------------------------------------ matcher
def _far_vector() -> np.ndarray:
    """A unit vector pointing away from every playbook pattern (similarity well below the threshold)."""
    vectors = matcher.pattern_vectors()
    away = -np.mean(np.stack(list(vectors.values())), axis=0)
    return (away / np.linalg.norm(away))[None, :].astype(np.float32)


def test_issue_without_a_category_entry_and_low_similarity_gets_investigate_unknown():
    for category in (None, "no_such_category"):
        found = matcher.match(category, "Compute node", _far_vector(), ["some unrelated message"])
        assert found["entry_id"] == matcher.FALLBACK_ID and found["step"] == "fallback"
        assert found["closest"]["similarity"] < matcher.MATCH_THRESHOLD
    assert matcher.match(None, None, None)["entry_id"] == matcher.FALLBACK_ID      # nothing to compare


def test_issue_with_a_category_entry_never_falls_back_even_at_low_similarity():
    for category in ACTIONS:
        for template_vecs in (_far_vector(), None):
            found = matcher.match(category, "Nowhere", template_vecs, ["x"])
            assert found["entry_id"] != matcher.FALLBACK_ID and found["entry"]["category"] == category
            assert found["threshold"] is None                            # the threshold applies across categories only


def test_team_entry_wins_when_category_and_component_both_match():
    vectors = matcher.pattern_vectors()
    for team_id in TEAM_IDS:
        team = matcher.entry(team_id)
        generated = matcher.generated_entry(team["category"])
        # even when the templates look exactly like the generated entry's pattern
        found = matcher.match(team["category"], team["component"], vectors[generated["id"]][None, :], ["x"])
        assert found["entry_id"] == team_id and found["step"] == "category and component"
        checks, sources = matcher.checks_for(found["entry"])
        assert set(generated["checks"]) <= set(checks) and sources == [team_id, generated["id"]]


def test_similarity_breaks_ties_within_a_category_and_decides_across_categories():
    vectors = matcher.pattern_vectors()
    found = matcher.match("storage_io", "Network", vectors["storage-io"][None, :], ["x"])        # no same-component entry
    assert found["entry_id"] == "storage-io" and found["step"] == "category"
    found = matcher.match("storage_io", "Network", vectors["io-filesystem-repeated"][None, :], ["x"])
    assert found["entry_id"] == "io-filesystem-repeated" and found["step"] == "category"
    found = matcher.match("no_such_category", "Any", vectors["kernel-cpu-errors"][None, :], ["x"])
    assert found["entry_id"] == "kernel-cpu-errors" and found["step"] == "similarity"


# ------------------------------------------------------------------ cards on synthetic agent outputs (no data needed)
def _fake(monkeypatch, asof):
    templates = {1: {"template": "KERNEL INFO <*> double-hummer alignment exceptions", "category": "kernel_system",
                     "component": "KERNEL", "lexsev": 1, "first_line": 10},
                 2: {"template": "KERNEL INFO CE sym <*>, at <*>, mask <*>", "category": "memory_error",
                     "component": "KERNEL", "lexsev": 2, "first_line": 20}}
    evidence = [{"tpl": "2", "template": templates[2]["template"], "category": "memory_error", "component": "KERNEL",
                 "last_hour": 40, "usual_per_hour": 1.0, "ratio": 20.5, "severity": 2, "example_line_no": 20}]
    vectors = matcher.pattern_vectors()
    monkeypatch.setattr(card_builder.store, "templates", lambda system: templates)
    monkeypatch.setattr(card_builder.store, "evidence", lambda system, e, top=6: evidence)
    monkeypatch.setattr(card_builder.matcher, "template_vectors", lambda system, tpls: vectors["memory-error"][None, :])
    row = {"category": "memory_error", "title": "Memory errors", "priority": "High", "sources": ["forecast"],
           "confidence": {"kind": "forecast", "level": "Weak", "text": "t", "hit_rate": 0.12, "base_rate": 0.07},
           "entities": ["R00-M0"], "entity_count": 1,
           "impact": {"level": "Low", "scope": 1, "severity": 2, "rule": "r"}, "expected_recovery": None,
           "groups": [], "why": ["w"]}
    pred = {"available": True, "at": asof - 300, "horizon": 120, "tier": "High", "probability": 0.3,
            "time_to_incident": {"tier": "High", "within_min": 120, "text": "High risk within 2 h"},
            "drivers": [{"feature": "lr_cat_memory_error", "short": "Memory errors (1 h)", "value_text": "5×",
                         "contribution": 0.4, "category": "memory_error"}]}
    corr = {"incidents": [{"key": "G1", "name": "Memory errors", "entities": 3, "categories": ["memory_error"],
                           "root_cause": {"category": "memory_error", "name": "Memory errors", "why": ["first"],
                                          "first_entity": "R00-M0", "first_seen": asof - 3600, "first_line": 20}}]}
    return row, pred, corr


def test_synthetic_card_has_every_field_and_only_playbook_actions(monkeypatch):
    from app.agents.base import Ctx
    asof = 1_118_000_000
    row, pred, corr = _fake(monkeypatch, asof)
    for prediction, correlation in ((pred, corr), ({}, {}), ({"available": False, "reason": "x"}, {"incidents": []})):
        cards = card_builder.build_cards(Ctx("bgl", asof), [row], [row], prediction, correlation, {"available": False})
        assert len(cards) == 1
        card = cards[0]
        assert all(field in card and card[field] is not None for field in card_builder.FIELDS)
        known = _playbook_actions()
        assert all((card["playbook"]["id"], step["text"], step["tier"], step["needs_approval"]) in known
                   for step in card["actions"])
        assert max(_times(card)) <= asof
        assert card["expected_recovery"]["measured"] is False and "Not measured" in card["expected_recovery"]["text"]
        assert card["first_warning"]["available"] is False
    assert cards[0]["root_cause"]["identified"] is False
    card = card_builder.build_cards(Ctx("bgl", asof), [row], [row], pred, corr, {})[0]
    assert card["playbook"]["id"] == "memory-ecc-rising" and card["playbook"]["origin"] == "team"   # team wins
    assert card["playbook"]["checks_from"] == ["memory-ecc-rising", "memory-error"]
    assert card["priority"]["score"] == pytest.approx(3 * 1 / 2)        # High risk x Low impact / medium effort


def test_forecast_only_card_says_monitor_below_the_act_hit_rate_and_shows_both_rates(monkeypatch):
    from app.agents.base import Ctx
    asof = 1_118_000_000
    row, pred, corr = _fake(monkeypatch, asof)
    card = card_builder.build_cards(Ctx("bgl", asof), [row], [row], pred, corr, {})[0]
    assert card["wording"]["verb"] == "monitor and verify"
    assert card["wording"]["hit_rate"] == 0.12 and card["wording"]["base_rate"] == 0.07
    assert "12%" in card["wording"]["rule"] and "7%" in card["wording"]["rule"]
    reliable = dict(row, confidence=dict(row["confidence"], level="Strong", hit_rate=0.6))
    assert card_builder.build_cards(Ctx("bgl", asof), [reliable], [reliable], pred, corr, {})[0]["wording"]["verb"] == "act"
    strong_but_rare = dict(row, confidence=dict(row["confidence"], level="Strong", hit_rate=0.07))
    card = card_builder.build_cards(Ctx("bgl", asof), [strong_but_rare], [strong_but_rare], pred, corr, {})[0]
    assert card["wording"]["verb"] == "monitor and verify"               # a high lift alone is not enough


def test_observed_issue_says_act(monkeypatch):
    from app.agents.base import Ctx
    asof = 1_118_000_000
    row, pred, corr = _fake(monkeypatch, asof)
    observed = dict(row, sources=["observed"], priority="Observed",
                    confidence={"kind": "observed", "level": "Observed", "text": "happening now"})
    card = card_builder.build_cards(Ctx("bgl", asof), [observed], [observed], pred, corr, {})[0]
    assert card["wording"]["verb"] == "act" and card["wording"]["text"].startswith("Act: Drain the node")
    assert card["wording"]["hit_rate"] is None


# ------------------------------------------------------------------ cards from the real pipeline (BGL)
def _bgl_cases() -> list[dict]:
    """The BGL demo cases (warned, missed, false alarm) from reports/demo_cases.json."""
    from lp2 import common
    return json.loads((common.REPORTS / "demo_cases.json").read_text())["bgl"]["cases"]


def _bgl_warned_case() -> dict:
    """The BGL incident that was warned earliest."""
    return max((case for case in _bgl_cases() if case["kind"] == "warned"), key=lambda case: case["first_alarm_lead_min"])


def _bgl_times() -> list[int]:
    onset = _bgl_warned_case()["incident"]["onset"]
    times = [(onset - 160 * 60) // 300 * 300, (onset - 30 * 60) // 300 * 300]
    times += [case["at"] // 300 * 300 for case in _bgl_cases() if case["kind"] == "false_alarm"][:1]
    return times


@need_bgl
def test_agent_pipeline_end_to_end_bgl():
    """test_ui_backend.test_agent_pipeline_end_to_end on a BGL incident (that test uses Thunderbird): every agent
    answers, sees nothing after the cursor, passes evidence on; the recommendation output keeps its actions and
    gains one card per action."""
    from app.agents.base import Ctx
    from app.agents.pipeline import run_agent, run_pipeline
    t = (_bgl_warned_case()["incident"]["onset"] - 160 * 60) // 300 * 300
    result = run_pipeline(Ctx("bgl", t))
    assert [step["agent"] for step in result["steps"]] == ["correlation", "prediction", "recommendation", "coordinator"]
    corr, pred, rec = result["correlation"], result["prediction"], result["recommendation"]
    assert all(agent["status"] == "ok" and agent["trace"] for agent in (corr, pred, rec))
    assert all(incident["start"] < t and incident["end"] <= t for incident in corr["output"]["incidents"])
    assert corr["output"]["incidents"][0]["root_cause"] is not None
    assert pred["output"]["at"] <= t and pred["output"]["tier"] in ("High", "Medium", "Low")
    actions = rec["output"]["actions"]
    assert actions and all(action["next_action"] and action["confidence"]["level"] and action["impact"]["level"]
                           for action in actions)
    assert len(rec["output"]["cards"]) == len(actions)
    assert any(call["tool"] == "playbook_cards" and call["status"] == "ok" for call in rec["trace"])
    assert run_agent("recommendation", Ctx("bgl", t))["status"] == "ok"


@need_bgl
def test_bgl_cards_have_every_field_playbook_actions_the_wording_rule_and_nothing_after_asof():
    from app.agents.base import Ctx
    from app.agents.pipeline import run_agent, run_pipeline
    known = _playbook_actions()
    seen = 0
    for t in _bgl_times():
        for rec in (run_pipeline(Ctx("bgl", t))["recommendation"], run_agent("recommendation", Ctx("bgl", t))):
            assert rec["status"] == "ok"
            output = rec["output"]
            assert "actions" in output and "forecast" in output and "policy" in output   # earlier keys kept
            assert len(output["cards"]) == len(output["actions"])
            scores = [card["priority"]["score"] for card in output["cards"]]
            assert scores == sorted(scores, reverse=True)
            for card in output["cards"]:
                seen += 1
                assert all(field in card and card[field] is not None for field in card_builder.FIELDS), card["id"]
                assert all((card["playbook"]["id"], step["text"], step["tier"], step["needs_approval"]) in known
                           for step in card["actions"])
                assert not any(step["needs_approval"] and step["tier"] == "immediate" for step in card["actions"])
                assert card["playbook"]["id"] != matcher.FALLBACK_ID              # every agent category has an entry
                assert max(_times(card)) <= t, card["id"]
                assert card["time_to_failure"]["estimate"] is True
                assert card["wording"]["verb"] == _expected_verb(card)
    assert seen > 0


@need_bgl
def test_replay_case_card_shows_the_first_warning_and_the_actions_listed_then():
    """At the BGL incident warned earliest (reports/demo_cases.json), the card shows the first alarm, as many
    minutes before the onset as the demo case says, and the actions the cards listed at that alarm."""
    from app.agents.base import Ctx
    from app.agents.pipeline import run_pipeline
    case = _bgl_warned_case()
    onset = case["incident"]["onset"]
    asof = onset // 300 * 300 + 300                                     # first replay moment after the onset
    cards = run_pipeline(Ctx("bgl", asof))["recommendation"]["output"]["cards"]
    assert cards
    known = _playbook_actions()
    for card in cards:
        warning = card["first_warning"]
        assert warning["available"] is True
        assert round((onset - warning["at"]) / 60) == case["first_alarm_lead_min"]
        assert warning["run_start"] <= warning["at"] <= warning["last_alarm"] <= asof
        assert warning["listed_then"] and warning["issue_text"]
        for listed in warning["listed_then"]:
            assert all((listed["playbook_id"], step["text"], step["tier"], step["needs_approval"]) in known
                       for step in listed["actions"])
