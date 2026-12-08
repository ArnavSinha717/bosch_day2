"""Skeptic (app/skeptic.py): no check reads data after the replay time, the daily-rhythm percentiles come from
training bins only, and the verdict rule gives the documented result for every combination of checks.

The first tests run on synthetic tables, so they need no data bundle; the last ones repeat the key checks on the
real dashboard tables when the bundle is present."""
import itertools

import numpy as np
import pytest

from app import skeptic as SK
from lp2.uidata import UI

BIN = SK.BIN
B0 = 6_000_000                      # an arbitrary first bin (epoch / 300)
DAYS, TRAIN_DAYS = 12, 8
NAMES = {"D0_error_ratio": "D0", "D2_iforest_stat": "D2", "D3_iforest_sem": "D3"}
need_ui = pytest.mark.skipif(not (UI / "bgl_detect.parquet").exists(), reason="UI tables not built")


def synth(seed: int = 0) -> SK.Tables:
    """Twelve days of 5-minute bins: lines with a daily rhythm, three detectors, three message types."""
    rng = np.random.default_rng(seed)
    b = np.arange(B0, B0 + DAYS * 288)
    hour = (b * BIN // 3600) % 24
    total = rng.poisson(200 + 30 * hour)
    tpl_rows = []
    for k, n in zip(b, total):                 # type 0 routine (sev 0), type 1 warning (sev 1), type 2 error (sev 2)
        e = int(rng.binomial(n, 0.04))
        w = int(rng.binomial(n - e, 0.3))
        tpl_rows += [(k, 0, n - e - w), (k, 1, w), (k, 2, e)]
    tb = np.array([r for r in tpl_rows if r[2] > 0], np.int64)
    err = np.zeros(b.size, np.int64)
    np.add.at(err, tb[tb[:, 1] == 2, 0] - B0, tb[tb[:, 1] == 2, 2])
    scores = {k: rng.normal(size=b.size) for k in NAMES}
    tr = (b - B0) < TRAIN_DAYS * 288
    return SK.Tables(det_bin=b, scores=scores, thresholds={k: float(np.percentile(v[tr], 95)) for k, v in scores.items()},
                     train=(int(B0 * BIN), int((B0 + TRAIN_DAYS * 288) * BIN)),
                     act_bin=b, act_total=total, act_err=err,
                     tpl_bin=tb[:, 0], tpl_id=tb[:, 1], tpl_n=tb[:, 2],
                     tpl_keys=np.array([0, 1, 2]), tpl_sev=np.array([0, 1, 2], np.int8), tpl_text={0: "routine", 1: "warning", 2: "error"})


def scramble_after(T: SK.Tables, cut: int, seed: int = 1) -> SK.Tables:
    """A copy of T in which every value of every bin at or after `cut` is replaced by something very different."""
    rng = np.random.default_rng(seed)
    d = T.det_bin >= cut
    a = T.act_bin >= cut
    t = T.tpl_bin >= cut
    sc = {k: np.where(d, 1e6, v) for k, v in T.scores.items()}            # every later bin flagged by every detector
    tid = T.tpl_id.copy()
    tid[t] = 0                                                           # later lines all routine ...
    tn = T.tpl_n.copy()
    tn[t] = tn[t] * 1000 + rng.integers(1, 50, int(t.sum()))             # ... and a thousand times more of them
    return SK.replace(T, scores=sc, act_total=np.where(a, T.act_total * 1000, T.act_total),
                      act_err=np.where(a, 0, T.act_err), tpl_id=tid, tpl_n=tn)


def regions_at(T: SK.Tables, model: str, asof: int, lo: int | None = None) -> dict:
    """Detector regions as store.anomalies builds them (runs of flagged bins in [lo, asof), gaps <= 2 bridged)."""
    from app.store import _runs
    cut = asof // BIN
    m = (T.det_bin < cut) & (T.det_bin >= (lo or 0) // BIN)
    b, s = T.det_bin[m], T.scores[model][m]
    flag = np.flatnonzero(s >= T.thresholds[model])
    regs = []
    for s0, s1, _ in _runs(b[flag]):
        k = flag[(b[flag] >= s0) & (b[flag] <= s1)]
        pk = k[np.argmax(s[k])]
        regs.append({"start": s0 * BIN, "end": s1 * BIN + BIN, "peak_t": int(b[pk]) * BIN, "bins": int(k.size)})
    return {"kind": "detector", "model": model, "regions": regs}


def _review(T, res, asof):
    import copy
    return SK.review("synthetic", copy.deepcopy(res), asof, T=T, names=NAMES)


# ------------------------------------------------------------------ no check reads data after asof
def test_until_drops_every_bin_at_or_after_the_cut():
    T = synth()
    cut = B0 + 9 * 288 + 7
    U = T.until(cut)
    assert U.cut == cut
    for arr in (U.det_bin, U.act_bin, U.tpl_bin):
        assert arr.size and arr.max() < cut
    assert all(v.size == U.det_bin.size for v in U.scores.values())
    assert U.act_total.size == U.act_err.size == U.act_bin.size and U.tpl_id.size == U.tpl_n.size == U.tpl_bin.size
    assert U.until(cut + 50).cut == cut            # a later cut never re-opens hidden bins


@pytest.mark.parametrize("model", ["D3_iforest_sem", "D0_error_ratio"])
@pytest.mark.parametrize("day", [6.4, 9.3, 11.7])  # inside the training period, and twice in the test period
def test_no_check_reads_data_after_asof(model, day):
    """Verdicts and notes are identical when every value after the replay time is replaced."""
    T = synth()
    asof = int((B0 + day * 288) // 1 * BIN)
    asof -= asof % BIN
    cut = asof // BIN
    res = regions_at(T, model, asof)
    # also a region still open at the replay time, reaching past it (the Skeptic must clip it itself)
    res["regions"].append({"start": (cut - 3) * BIN, "end": (cut + 4) * BIN, "peak_t": (cut + 2) * BIN, "bins": 4})
    assert len(res["regions"]) >= 3
    a = _review(T, res, asof)["regions"]
    b = _review(scramble_after(T, cut), res, asof)["regions"]
    assert [r["verdict"] for r in a] == [r["verdict"] for r in b]
    assert [r["skeptic_notes"] for r in a] == [r["skeptic_notes"] for r in b]
    # the test can see a leak: without the cut, the scrambled future changes the open region's result
    leak_a = _review(T, res, None)["regions"][-1]
    leak_b = _review(scramble_after(T, cut), res, None)["regions"][-1]
    assert leak_a["skeptic_notes"] != leak_b["skeptic_notes"]


def test_a_region_open_at_the_replay_time_is_judged_only_up_to_it():
    T = synth()
    cut = B0 + 10 * 288
    r = {"start": (cut - 3) * BIN, "end": (cut + 4) * BIN, "peak_t": (cut + 2) * BIN, "bins": 4}
    out = _review(T, {"kind": "detector", "model": "D3_iforest_sem", "regions": [r]}, cut * BIN)["regions"][0]
    assert out["skeptic_span"][1] <= cut * BIN
    assert "covers" in out["skeptic_notes"][0] and "covers 7" not in out["skeptic_notes"][0]


def test_verdict_does_not_depend_on_where_the_view_starts():
    """A long anomaly cut by the left edge of the view gets the same verdict and reasons as the whole one."""
    T = synth()
    s0 = B0 + 10 * 288
    T = SK.replace(T, scores={**T.scores, "D3_iforest_sem": np.where((T.det_bin >= s0) & (T.det_bin < s0 + 12), 9.0,
                                                                       T.scores["D3_iforest_sem"])})
    asof = (s0 + 40) * BIN
    whole = [r for r in _review(T, regions_at(T, "D3_iforest_sem", asof), asof)["regions"]
             if r["start"] <= s0 * BIN < r["end"]][0]
    for lo in (s0 + 3, s0 + 8, s0 + 11):
        cut = [r for r in _review(T, regions_at(T, "D3_iforest_sem", asof, lo * BIN), asof)["regions"]
               if r["start"] == lo * BIN][0]
        assert cut["end"] - cut["start"] < whole["end"] - whole["start"]
        assert cut["skeptic_span"] == whole["skeptic_span"]
        assert (cut["verdict"], cut["skeptic_notes"]) == (whole["verdict"], whole["skeptic_notes"])


# ------------------------------------------------------------------ rhythm percentile: training bins only
def test_rhythm_percentile_uses_training_bins_only():
    T = synth()
    tr_end = T.train[1] // BIN
    # make every test-period bin enormous: if the test period leaked in, the percentiles would jump
    big = SK.replace(T, act_total=np.where(T.act_bin >= tr_end, 10**7, T.act_total),
                     act_err=np.where(T.act_bin >= tr_end, 10**6, T.act_err))
    rh = SK.rhythm_thresholds(big)
    m = (T.act_bin >= T.train[0] // BIN) & (T.act_bin < tr_end)
    hours = (T.act_bin * BIN // 3600) % 24
    for h in range(24):
        k = m & (hours == h)
        assert rh[h]["n"] == int(k.sum())
        assert rh[h]["lines"] == pytest.approx(np.percentile(T.act_total[k], 95))
        assert rh[h]["err"] == pytest.approx(np.percentile(T.act_err[k], 95))
    assert rh == SK.rhythm_thresholds(T)


def test_rhythm_percentile_inside_training_uses_only_earlier_training_bins():
    T = synth()
    cut = B0 + 3 * 288 + 100                 # replay time on day 4 of the training period
    rh = SK.rhythm_thresholds(T.until(cut))
    hours = (T.act_bin * BIN // 3600) % 24
    for h in range(24):
        k = (T.act_bin < cut) & (hours == h)
        assert rh[h]["n"] == int(k.sum())
        assert rh[h]["lines"] == pytest.approx(np.percentile(T.act_total[k], 95))


def test_rhythm_falls_back_to_all_training_bins_when_an_hour_has_little_history():
    T = synth()
    cut = B0 + 11                            # 55 minutes into the data: under 12 bins at every hour
    rh = SK.rhythm_thresholds(T.until(cut))
    assert {v["n"] for v in rh.values()} == {11}
    assert rh[0]["lines"] == pytest.approx(np.percentile(T.act_total[:11], 95))


# ------------------------------------------------------------------ the checks themselves
def test_noise_rejects_a_routine_flood_and_keeps_an_error_burst():
    T = synth()
    s0 = B0 + 10 * 288
    flood = SK.replace(T, tpl_n=np.where((T.tpl_bin >= s0) & (T.tpl_bin < s0 + 3) & (T.tpl_id == 0), 10**5, T.tpl_n))
    r = {"start": s0 * BIN, "end": (s0 + 3) * BIN, "peak_t": s0 * BIN, "bins": 3}
    ok, note, facts = SK.check_noise(flood, r)
    assert not ok and facts["top_tpl"] == 0 and facts["top_share"] >= 0.5 and facts["error_share"] < 0.05
    assert note.startswith("Failed")
    burst = SK.replace(T, tpl_n=np.where((T.tpl_bin >= s0) & (T.tpl_bin < s0 + 3) & (T.tpl_id == 2), 10**5, T.tpl_n))
    ok, _, facts = SK.check_noise(burst, r)
    assert ok and facts["top_error_like"]


def test_persistence_and_agreement():
    T = synth()
    s0 = B0 + 10 * 288
    one = {"start": s0 * BIN, "end": (s0 + 1) * BIN, "peak_t": s0 * BIN, "bins": 1}
    two = {"start": s0 * BIN, "end": (s0 + 2) * BIN, "peak_t": s0 * BIN, "bins": 2}
    assert not SK.check_persistence(T, one)[0] and SK.check_persistence(T, two)[0]
    on = SK.replace(T, scores={**T.scores, "D0_error_ratio": np.where(T.det_bin == s0 + 1, 99.0, -99.0)})
    assert SK.check_agreement(on, two, "D3_iforest_sem", NAMES)[0]          # D3 region: D0 is asked
    assert not SK.check_agreement(on, one, "D3_iforest_sem", NAMES)[0]
    assert "D2" in SK.check_agreement(on, two, "D0_error_ratio", NAMES)[1]  # D0 region: D2 is asked


# ------------------------------------------------------------------ verdict rule
@pytest.mark.parametrize("p,a,d,n", list(itertools.product([True, False], repeat=4)))
def test_verdict_rule_for_every_combination(p, a, d, n):
    passes = int(p) + int(a) + int(d)
    expected = "rejected" if not n else {3: "confirmed", 2: "downgraded"}.get(passes, "rejected")
    assert SK.verdict_of({"persistence": p, "agreement": a, "daily_rhythm": d, "noise": n}) == expected


def test_review_adds_verdict_and_one_sentence_per_check():
    T = synth()
    asof = (B0 + 11 * 288) * BIN
    res = _review(T, regions_at(T, "D3_iforest_sem", asof), asof)
    assert res["regions"]
    for r in res["regions"]:
        assert r["verdict"] in SK.VERDICTS
        assert len(r["skeptic_notes"]) == 4 and all(s.endswith(".") for s in r["skeptic_notes"])
    assert sum(res["skeptic"]["counts"].values()) == len(res["regions"])
    other = {"kind": "forecast", "model": "forecast", "regions": [{"start": 0, "end": BIN}]}
    assert "verdict" not in SK.review("synthetic", other, asof, T=T, names=NAMES)["regions"][0]


# ------------------------------------------------------------------ the same on the real tables
@need_ui
@pytest.mark.parametrize("system", ["bgl"])   # Day 1 review scope: BGL only
def test_real_tables_no_reads_after_asof(system):
    from app import store
    T = SK.tables(system)
    assert T.train == tuple(store._detect(system)[1]["train"])            # training period from the detector meta
    t0, t1 = store._detect(system)[1]["test"]
    model = store.anomaly_models(system)["default"]
    for asof in (t0 + (t1 - t0) // 3 // BIN * BIN, t0 + 2 * (t1 - t0) // 3 // BIN * BIN):
        res = store.anomalies(system, model, asof - 7 * 86400, asof, asof)
        a = SK.review(system, {**res, "regions": [dict(r) for r in res["regions"]]}, asof)["regions"]
        b = SK.review(system, {**res, "regions": [dict(r) for r in res["regions"]]}, asof,
                      T=scramble_after(T, asof // BIN))["regions"]
        assert a and [r["skeptic_notes"] for r in a] == [r["skeptic_notes"] for r in b]


@need_ui
def test_api_anomalies_carry_verdicts():
    from fastapi.testclient import TestClient
    from app import store
    from app.server import app
    client = TestClient(app)
    for system in ("bgl",):                    # Day 1 review scope: BGL only
        model = store.anomaly_models(system)["default"]
        t0, t1 = store._detect(system)[1]["test"]
        asof = (t0 + (t1 - t0) // 2) // BIN * BIN
        js = client.get("/api/anomalies", params={"system": system, "model": model, "start": asof - 14 * 86400,
                                                  "end": asof, "asof": asof}).json()
        assert js["regions"] and all(r["verdict"] in SK.VERDICTS and len(r["skeptic_notes"]) == 4 for r in js["regions"])
        assert all(r["end"] <= asof for r in js["regions"])


@need_ui
def test_real_verdicts_do_not_depend_on_the_view_window():
    from app import store
    model = store.anomaly_models("bgl")["default"]
    t0, t1 = store._detect("bgl")[1]["test"]
    full = SK.review("bgl", store.anomalies("bgl", model, t0, t1, t1, limit=10**9), t1)["regions"]
    long = [r for r in full if r["end"] - r["start"] >= 3 * BIN]
    assert long
    for r in long:
        lo = r["end"] - BIN                           # a view that starts at the anomaly's last bin
        part = SK.review("bgl", store.anomalies("bgl", model, lo, t1, t1), t1)["regions"][0]
        assert part["start"] == lo and part["skeptic_span"] == r["skeptic_span"]
        assert (part["verdict"], part["skeptic_notes"]) == (r["verdict"], r["skeptic_notes"])


@need_ui
def test_api_passes_the_replay_time_to_the_skeptic():
    """Inside the training period the rhythm percentiles depend on the replay time, so a server that dropped `asof`
    would give different reasons."""
    from fastapi.testclient import TestClient
    from app import store
    from app.server import app
    model = store.anomaly_models("bgl")["default"]
    tr0, _ = store._detect("bgl")[1]["train"]
    asof = (tr0 + 40 * 86400) // BIN * BIN
    params = {"system": "bgl", "model": model, "start": asof - 30 * 86400, "end": asof, "asof": asof}
    js = TestClient(app).get("/api/anomalies", params=params).json()
    assert js["regions"]
    plain = store.anomalies("bgl", model, asof - 30 * 86400, asof, asof)
    at = SK.review("bgl", {**plain, "regions": [dict(r) for r in plain["regions"]]}, asof)["regions"]
    retro = SK.review("bgl", {**plain, "regions": [dict(r) for r in plain["regions"]]}, None)["regions"]
    assert [r["skeptic_notes"] for r in js["regions"]] == [r["skeptic_notes"] for r in at]
    assert [r["skeptic_notes"] for r in at] != [r["skeptic_notes"] for r in retro]
