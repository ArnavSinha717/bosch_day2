"""Node watchlist (lp2/noderisk.py): features never see the future, labels are never features, the watchlist shows
nothing computed after the replay time, and the report keeps the baseline next to the model."""
import json

import numpy as np
import polars as pl
import pytest

from lp2 import noderisk as N
from lp2.semantic import NAMES

H = N.HOUR
T0 = 1_120_000_000 // H * H


def _synthetic(seed: int = 0, n: int = 6000, days: int = 12):
    """Random BGL-like lines on two midplanes: error-like and info templates, some labelled as alerts."""
    rng = np.random.default_rng(seed)
    nodes = [f"R0{m}-M{h}-N{k}-C:J0{k}-U01" for m in (1, 2) for h in (0,) for k in range(6)]
    tpl = pl.DataFrame({"tpl": [1, 2, 3, 4], "lexsev": [0, 2, 3, 0],
                        "template": ["KERNEL INFO ok", "KERNEL INFO error <*>", "APP FATAL failed", "KERNEL FATAL interrupt"],
                        "category": [NAMES[0], NAMES[1], NAMES[2], NAMES[3]]})
    ts = np.sort(T0 + rng.integers(0, days * 86400, n))
    ev = pl.DataFrame({"line_no": np.arange(1, n + 1), "ts": ts,
                       "node": [nodes[i] for i in rng.integers(0, len(nodes), n)],
                       "tpl": rng.integers(1, 5, n)})
    lab = ["KERNDTLB" if x < 0.15 else None for x in rng.random(n)]
    return ev.with_columns(pl.Series("label", lab, dtype=pl.String)), tpl


def _nodehours(ev: pl.DataFrame, tpl: pl.DataFrame) -> N.NodeHours:
    import duckdb
    con = duckdb.connect()
    con.register("ev_t", ev.to_arrow())
    con.register("tp_t", tpl.to_arrow())
    return N.NodeHours.from_duckdb(con, "ev_t", "tp_t")


def _features_at(nh: N.NodeHours, names: list[str], j: np.ndarray) -> np.ndarray:
    node = np.searchsorted(nh.nodes, np.asarray(names))
    assert (nh.nodes[node] == np.asarray(names)).all()
    return nh.features(node, j)


def test_features_unchanged_when_later_lines_are_removed():
    ev, tpl = _synthetic()
    full = _nodehours(ev, tpl)
    node, j = full.samples(T0 // H + 24, T0 // H + 11 * 24)
    rng = np.random.default_rng(1)
    for jj in rng.choice(np.unique(j), 12, replace=False):
        m = j == jj
        names = full.nodes[node[m]]
        cut = _nodehours(ev.filter(pl.col("ts") <= int(jj) * H), tpl)     # only lines at or before t
        a = full.features(node[m], j[m])
        b = _features_at(cut, list(names), j[m])
        assert np.array_equal(a, b), f"features at t={int(jj) * H} changed when later lines were removed"


def test_labels_are_not_features():
    assert not {"label", "alert", "y", "target", "n_alert"} & set(N.FEATURES)
    ev, tpl = _synthetic()
    a = _nodehours(ev, tpl)
    b = _nodehours(ev.with_columns(pl.lit(None, dtype=pl.String).alias("label")), tpl)   # labels removed
    c = _nodehours(ev.with_columns(pl.col("label").shuffle(seed=3)), tpl)                # labels moved
    node, j = a.samples(T0 // H + 24, T0 // H + 11 * 24)
    fa = a.features(node, j)
    for other in (b, c):
        assert np.array_equal(fa, _features_at(other, list(a.nodes[node]), j))


def test_target_window_is_the_next_24_hours():
    tpl = pl.DataFrame({"tpl": [1], "lexsev": [0], "template": ["KERNEL INFO ok"], "category": [NAMES[0]]})
    t = T0 + 100 * H
    ts = [t - 3600, t, t + 1, t + 86400, t + 86401]
    for k, (alert_at, want) in enumerate([(t, False), (t + 1, True), (t + 86400, True), (t + 86401, False)]):
        ev = pl.DataFrame({"line_no": list(range(len(ts))), "ts": ts, "node": ["R01-M0-N0"] * len(ts), "tpl": [1] * len(ts),
                           "label": ["X" if x == alert_at else None for x in ts]}, schema_overrides={"label": pl.String})
        nh = _nodehours(ev, tpl)
        assert bool(nh.target(np.array([0]), np.array([t // H]))[0]) is want, (k, alert_at)


def test_watchlist_returns_nothing_after_asof(monkeypatch):
    from app import store
    hours = [T0 + k * H for k in range(5)]
    tab = pl.DataFrame({"t": np.repeat(hours, 3), "split": ["test"] * 15, "rank": np.tile([1, 2, 3], 5).astype(np.int8),
                        "node": [f"R01-M0-N{i}" for i in range(15)], "midplane": ["R01-M0"] * 15,
                        "score": np.linspace(0.9, 0.1, 15).astype(np.float32), "tier": ["High"] * 15,
                        "hit_rate": np.full(15, 0.5, np.float32), "reason1": ["a"] * 15, "reason2": ["b"] * 15,
                        "err_1h": np.ones(15, np.float32), "err_24h": np.ones(15, np.float32)})
    rep = {"chosen": "logreg", "status": "experimental", "sample": {"base_rate": {"val": 0.02, "test": 0.03}},
           "versus_random_node_on_validation": {"precision_at_10": 0.06, "random_node": 0.02, "beats_random": True},
           "tiers": {"rule": "r", **{s: {t: {"hit_rate": 0.5, "per_hour": 1.0} for t in N.TIERS} for s in ("val", "test")}}}
    monkeypatch.setattr(store, "_noderisk_table", lambda: tab)
    monkeypatch.setattr(store, "_noderisk_report", lambda: rep)
    for asof in (hours[2], hours[2] + 1, hours[2] + 1800, hours[3] - 1):
        w = store.node_watchlist("bgl", asof)
        assert w["available"] and w["at"] < asof and w["at"] == max(h for h in hours if h < asof)
        assert {n["node"] for n in w["nodes"]} == set(tab.filter(pl.col("t") == w["at"])["node"])
    assert not store.node_watchlist("bgl", hours[0])["available"]          # nothing before the first hour


@pytest.mark.skipif(not N.TABLE_PATH.exists(), reason="node watchlist table not built")
def test_watchlist_table_has_no_label_and_respects_asof():
    from app import store
    store._noderisk_table.cache_clear()
    tab = store._noderisk_table()
    assert not {"label", "alert", "y", "target"} & set(tab.columns)
    ts = tab["t"].unique().sort().to_numpy()
    for t in ts[:: max(1, ts.size // 7)]:
        w = store.node_watchlist("bgl", int(t))          # asof exactly on an hour: that hour is not yet complete
        assert not w["available"] or w["at"] < int(t)


def test_report_has_baseline_row():
    rep = json.loads(N.REPORT_PATH.read_text(encoding="utf-8"))
    base = rep["rankers"]["baseline"]["test"]
    for k in ("precision_at_10", "recall_at_10", "average_precision", "base_rate"):
        assert base[k] is not None
    assert any(r["ranker"] == "baseline" and r["period"] == "test" for r in rep["table"])
    assert rep["chosen"] in ("baseline", "logreg")


def test_bgl_level_field_makes_a_line_error_like():
    """A FATAL-level line counts as error-like even when its words do not (lexical severity 0)."""
    tpl = pl.DataFrame({"tpl": [1, 2], "lexsev": [0, 0], "template": ["KERNEL INFO ok", "KERNEL FATAL data storage interrupt"],
                        "category": [NAMES[0], NAMES[0]]})
    t = T0 + 100 * H
    ev = pl.DataFrame({"line_no": [1, 2, 3], "ts": [t - 100, t - 50, t - 10], "node": ["R01-M0-N0"] * 3, "tpl": [1, 2, 2],
                       "label": [None, None, None]}, schema_overrides={"label": pl.String})
    X = _nodehours(ev, tpl).features(np.array([0]), np.array([t // H]))
    assert X[0, N.FEATURES.index("err_1h")] == 2


def test_own_week_features_compare_today_with_the_week_before():
    """err_prev_week counts the week before the last 24 h; above-usual is today's count minus a usual day."""
    tpl = pl.DataFrame({"tpl": [1], "lexsev": [2], "template": ["KERNEL INFO error"], "category": [NAMES[1]]})
    t = T0 + 400 * H
    before = [t - 86400 - k * 3600 for k in range(1, 15)]          # 14 lines in the week before the last day
    today = [t - k * 600 for k in range(1, 5)]                        # 4 lines in the last 24 h
    ts = sorted(before + today)
    ev = pl.DataFrame({"line_no": list(range(len(ts))), "ts": ts, "node": ["R01-M0-N0"] * len(ts), "tpl": [1] * len(ts),
                       "label": [None] * len(ts)}, schema_overrides={"label": pl.String})
    X = _nodehours(ev, tpl).features(np.array([0]), np.array([t // H]))[0]
    assert X[N.FEATURES.index("err_prev_week")] == 14
    assert X[N.FEATURES.index("err_24h_above_usual")] == 4 - 14 / 7
    assert X[N.FEATURES.index("new_err_cats_24h")] == 0
