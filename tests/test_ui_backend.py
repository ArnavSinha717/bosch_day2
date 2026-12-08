"""Dashboard backend: replay never leaks the future, explanations come from the same model as the replay,
grouping matches the published correlation algorithm, labels stay hidden in replay, and the API answers."""
import json

import numpy as np
import pytest

from lp2 import common as C
from lp2.groups import merge
from lp2.uidata import UI

need_ui = pytest.mark.skipif(not (UI / "thunderbird_replay_H120.parquet").exists(), reason="UI tables not built")


def test_merge_matches_correlate_on_random_streams():
    """groups.merge on stream rows gives the same partition as correlate._merge on log lines."""
    from lp2.correlate import _merge, _streams
    rng = np.random.default_rng(0)
    n = 4000
    ts = np.sort(rng.integers(0, 6 * 86400, n))
    cat = rng.integers(0, 4, n)
    ent = rng.integers(0, 12, n)
    cid = _streams(ts, cat * 100 + ent)
    lines_comp = _merge(cid, ts, cat, ent)
    k = cid.max() + 1
    st, en = np.full(k, np.iinfo(np.int64).max), np.full(k, np.iinfo(np.int64).min)
    np.minimum.at(st, cid, ts)
    np.maximum.at(en, cid, ts)
    c_cat, c_ent = np.zeros(k, np.int64), np.zeros(k, np.int64)
    c_cat[cid], c_ent[cid] = cat, ent
    comp, edges = merge(st, en, c_cat, c_ent)
    # same partition: stream -> component mapping agrees up to relabelling
    a, b = lines_comp, comp[cid]
    pairs = set(zip(a.tolist(), b.tolist()))
    assert len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))
    assert all(r in ("entity", "category") for *_, r in edges)


def test_merge_edges_explain_every_union():
    st = np.array([0, 100, 5000, 5100])
    en = np.array([200, 300, 5200, 5300])
    cat = np.array([0, 1, 2, 2])
    ent = np.array([7, 7, 1, 2])
    comp, edges = merge(st, en, cat, ent)
    assert comp[0] == comp[1] and comp[2] == comp[3] and comp[0] != comp[2]
    assert (0, 1, "entity") in edges and (2, 3, "category") in edges


@need_ui
@pytest.mark.parametrize("system", ["bgl", "thunderbird"])
def test_replay_groups_use_only_the_past(system):
    from app import store
    _, meta = store.replay(system, 120)
    o = meta["cases"]["warned"][0]["onset"]
    asof = (o - 3600) // 300 * 300
    lo, hi = asof - 12 * 3600, asof + 6 * 3600
    W = store.window(system, lo, hi, asof)
    for g in W["groups"]:
        assert g["start"] < asof and g["end"] < asof
    retro = {g["key"]: g for g in store.window(system, lo, hi, None)["groups"]}
    S = store.streams(system)
    # every replay stream's line count is at most its full count, and only lines before the cursor are counted
    for j, i in enumerate(W["ids"]):
        assert W["lines"][j] <= S.lines[i]
        assert W["end"][j] < asof
    assert len(retro) >= 1


@need_ui
def test_activity_and_risk_respect_cursor():
    from app import store
    _, meta = store.replay("thunderbird", 120)
    o = meta["cases"]["warned"][0]["onset"]
    asof = (o - 1800) // 300 * 300
    a = store.activity("thunderbird", asof - 6 * 3600, asof + 6 * 3600, asof, ["total", "err", "alerts"])
    assert "alerts" not in a["series"]                     # benchmark labels are retrospective only
    assert max(a["t"]) < asof
    r = store.risk_series("thunderbird", 120, asof - 6 * 3600, asof + 6 * 3600, asof)
    assert max(r["e"]) <= asof
    assert all(x["onset"] < asof for x in r["onsets"])
    assert all(ep["end"] <= asof for ep in r["alarm_episodes"])
    full = store.risk_series("thunderbird", 120, asof - 6 * 3600, asof + 6 * 3600, None)
    assert any(x["onset"] == o for x in full["onsets"])     # visible in retrospective mode


@need_ui
@pytest.mark.parametrize("system", ["bgl", "thunderbird"])
def test_explanation_uses_the_replay_model(system):
    """risk_at recomputes the score with the saved fold model: same raw score and tier as the replay row."""
    from app import store
    df, meta = store.replay(system, 120)
    rng = np.random.default_rng(1)
    for f in range(len(meta["folds"])):
        rows = np.flatnonzero(df["fold"].to_numpy() == f)
        e = int(df["e"][int(rng.choice(rows))])
        r = store.risk_at(system, 120, e)
        assert r["available"] and r["consistency"]["match"] and r["consistency"]["tier_match"]
        assert r["model"]["fold"] == f
        assert 0 < r["probability"] < 1
        assert r["model"]["trained_on"][1] < e                  # trained strictly before the scored time


@need_ui
@pytest.mark.parametrize("system", ["bgl", "thunderbird"])
def test_fold_replay_reproduces_published_rolling_results(system):
    for H in (30, 60, 120, 360):
        m = json.loads((UI / f"{system}_replay_H{H}_meta.json").read_text(encoding="utf-8"))
        a, b = m["check"]["this_replay"], m["check"]["published_rolling"]
        assert a["recall"] == pytest.approx(b["recall"])
        assert a["false_alarms_per_day"] == pytest.approx(b["false_alarms_per_day"])
        assert a["ap"] == pytest.approx(b["ap"], abs=0.015)     # Platt vs isotonic calibration only


@need_ui
def test_raw_line_hides_benchmark_label_in_replay():
    from app import store
    _, meta = store.replay("bgl", 120)
    on = meta["onsets"][0]
    hidden = store.raw_line("bgl", on["first_line_no"], show_label=False)
    shown = store.raw_line("bgl", on["first_line_no"], show_label=True)
    assert hidden["text"] and hidden["label"] is None
    assert not hidden["text"].startswith(on["label"])
    assert shown["label"] == on["label"]


@need_ui
def test_api_routes():
    from fastapi.testclient import TestClient
    from app.server import app
    c = TestClient(app)
    m = c.get("/api/meta").json()
    assert {s["id"] for s in m["systems"]} >= {"bgl", "thunderbird", "hadoop"}
    tb = next(s for s in m["systems"] if s["id"] == "thunderbird")
    w = tb["replay"]["120"]["cases"]["warned"][0]
    t = (w["onset"] - 3600) // 300 * 300
    for path, p in [("activity", {"system": "thunderbird", "start": t - 7200, "end": t, "asof": t}),
                    ("risk_series", {"system": "thunderbird", "horizon": 120, "start": t - 7200, "end": t}),
                    ("groups", {"system": "thunderbird", "start": t - 7200, "end": t, "asof": t}),
                    ("risk_at", {"system": "thunderbird", "horizon": 120, "t": t}),
                    ("actions", {"system": "thunderbird", "horizon": 120, "asof": t}),
                    ("hadoop", {}), ("evaluation", {}), ("folds", {"system": "bgl"}),
                    ("risk_brief", {"system": "thunderbird", "t": t}), ("service_health", {"system": "thunderbird", "asof": t}),
                    ("anomaly_models", {"system": "bgl"}), ("agents", {}),
                    ("anomalies", {"system": "thunderbird", "model": "D0_error_ratio", "start": t - 7200, "end": t, "asof": t}),
                    ("agents/run", {"agent": "prediction", "system": "thunderbird", "asof": t})]:
        assert c.get(f"/api/{path}", params=p).status_code == 200, path
    assert c.get("/api/activity", params={"system": "nope", "start": 0, "end": 1}).status_code == 404
    assert c.get("/api/risk_at", params={"system": "bgl", "horizon": 45, "t": t}).status_code == 404
    assert c.get("/api/anomalies", params={"system": "bgl", "model": "nope", "start": t, "end": t + 1}).status_code == 404
    assert c.get("/api/agents/run", params={"agent": "nope", "system": "bgl", "asof": t}).status_code == 404
    acts = c.get("/api/actions", params={"system": "thunderbird", "horizon": 120, "asof": t}).json()
    for r in acts["rows"]:   # confidence is measured (forecast rows) or marked as observed; never invented
        assert r["confidence"]["kind"] in ("forecast", "observed")
        assert {"level", "scope", "expected_recovery"} <= set(r["impact"])


@need_ui
def test_evaluation_numbers_match_reports():
    from app import store
    E = store.evaluation()
    rep = json.loads((C.REPORTS / "pred_rolling_bgl.json").read_text(encoding="utf-8"))
    row = next(r for r in E["prediction"]["bgl"]["120"]["rows"] if r["model"] == "M5s_lgbm_US")
    assert row["ap"] == rep["horizons"]["120"]["M5s_lgbm_US"]["ranking"]["ap"]
    assert row["recall"] == rep["horizons"]["120"]["M5s_lgbm_US"]["at_budget"]["1.0"]["recall"]
    h = store.hadoop()
    assert h["methods"]["R3_logreg_loao"]["accuracy"] == pytest.approx(0.6364, abs=1e-3)


@need_ui
def test_tier_confidence_is_the_replay_hit_rate():
    """Confidence of a tier = share of past samples at that tier followed by an incident (from the replay rows)."""
    from app import store
    import polars as pl
    df, _ = store.replay("bgl", 120)
    ts = store.tier_stats("bgl", 120)
    for tier, v in ts["tiers"].items():
        sub = df.filter(pl.col("tier") == tier)
        assert v["n"] == sub.height and v["hit_rate"] == pytest.approx(float(sub["y"].mean()), abs=1e-4)


@need_ui
@pytest.mark.parametrize("system", ["bgl", "thunderbird"])
def test_risk_brief_matches_replay_rows(system):
    """The multi-horizon view reports the replay probability and tier of every horizon at that moment."""
    from app import store
    _, meta = store.replay(system, 120)
    t = (meta["cases"]["warned"][0]["onset"] - 3600) // 300 * 300
    for h in store.risk_brief(system, t)["horizons"]:
        if not h["available"]:
            continue
        df, _ = store.replay(system, h["horizon_min"])
        row = df.filter(df["e"] == h["at"]).row(0, named=True)
        assert h["tier"] == row["tier"] and h["probability"] == pytest.approx(row["prob"], abs=1e-3)


@need_ui
@pytest.mark.parametrize("system", ["bgl", "thunderbird"])
def test_detector_scores_match_published(system):
    """Dashboard detector scores reproduce the published test-period scores of lp2.detect."""
    meta = json.loads((UI / f"{system}_detect_meta.json").read_text(encoding="utf-8"))
    assert all(v["test_matches_published"] for v in meta["detectors"].values())


@need_ui
def test_anomalies_respect_the_cursor():
    from app import store
    _, meta = store.replay("thunderbird", 120)
    t = (meta["cases"]["warned"][0]["onset"] - 3600) // 300 * 300
    for m in ("D0_error_ratio", "D6_knn_stat_sem_normal_only", "forecast", "groups"):
        a = store.anomalies("thunderbird", m, t - 12 * 3600, t + 6 * 3600, t)
        assert all(r["start"] < t and r["peak_t"] < t for r in a["regions"]), m


@need_ui
def test_agent_pipeline_end_to_end():
    """Correlation -> prediction -> recommendation through the LangGraph graph: every agent answers, sees nothing
    after the cursor, passes evidence on, and recommendations carry measured confidence, impact and recovery."""
    from app.agents.base import Ctx
    from app.agents.pipeline import run_agent, run_pipeline
    from app import store
    _, meta = store.replay("thunderbird", 120)
    w = max(meta["cases"]["warned"], key=lambda c: c["lead_min"])
    t = (w["onset"] - 160 * 60) // 300 * 300
    P = run_pipeline(Ctx("thunderbird", t))
    assert [s["agent"] for s in P["steps"]] == ["correlation", "prediction", "recommendation", "coordinator"]
    corr, pred, rec = P["correlation"], P["prediction"], P["recommendation"]
    assert all(x["status"] == "ok" and x["trace"] for x in (corr, pred, rec))
    assert all(i["start"] < t and i["end"] <= t for i in corr["output"]["incidents"])
    assert corr["output"]["incidents"][0]["root_cause"] is not None
    assert pred["output"]["at"] <= t and pred["output"]["tier"] in ("High", "Medium", "Low")
    acts = rec["output"]["actions"]
    assert acts and all(a["next_action"] and a["confidence"]["level"] and a["impact"]["level"] for a in acts)
    # standalone runs work without upstream results
    assert run_agent("recommendation", Ctx("thunderbird", t))["status"] == "ok"
