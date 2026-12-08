"""Pattern warnings (lp2/patterns.py): cases and follow-ups are counted as defined, kept pairs meet the rule, and the
dashboard shows only triggers at or before the replay time, from a table without labels."""
import json

import duckdb
import numpy as np
import polars as pl
import pytest

from lp2 import patterns as P
from lp2.semantic import NAMES

T0 = 1_120_000_000


def _cases_and_follow_ups(ev: pl.DataFrame, tpl: pl.DataFrame) -> tuple[list, list]:
    con = duckdb.connect()
    con.register("ev_t", ev.to_arrow())
    con.register("tp_t", tpl.to_arrow())
    con.execute(f"CREATE TEMP TABLE cases AS {P.cases_sql('ev_t', 'tp_t')}")
    con.execute(f"CREATE TEMP TABLE follow_ups AS {P.follow_ups_sql('ev_t')}")
    cases = con.execute("SELECT node, t, a_cat FROM cases ORDER BY t").fetchall()
    follow = con.execute("SELECT node, t, a_cat, b_label, delay_s FROM follow_ups ORDER BY t").fetchall()
    return cases, follow


def test_a_case_starts_after_30_quiet_minutes_and_holds_when_the_alert_follows_within_30_minutes():
    tpl = pl.DataFrame({"tpl": [1, 2], "lexsev": [2, 0], "template": ["KERNEL INFO bad config", "KERNEL INFO ok"],
                        "category": [NAMES[13], NAMES[15]]})
    node = "R01-M0-N0-C:J02-U01"
    rows = [(T0, 1, None), (T0 + 100, 1, None),              # one case: the second line is within 30 min
            (T0 + 60, 2, "KERNRTSP"),                         # alert 60 s after the case
            (T0 + 100 + 1800 + 1, 1, None),                   # a new case: more than 30 min after the last line
            (T0 + 100 + 1800 + 1 + 1801, 2, "KERNRTSP")]      # 1801 s later: outside the window
    rows.sort()
    ev = pl.DataFrame({"line_no": list(range(len(rows))), "ts": [r[0] for r in rows], "node": [node] * len(rows),
                       "tpl": [r[1] for r in rows], "label": [r[2] for r in rows]}, schema_overrides={"label": pl.String})
    cases, follow = _cases_and_follow_ups(ev, tpl)
    assert [c[1] for c in cases] == [T0, T0 + 1901]
    assert follow == [(node, T0, NAMES[13], "KERNRTSP", 60)]


def test_warnings_use_only_triggers_at_or_before_asof(monkeypatch):
    from app import store
    tab = pl.DataFrame({"node": ["R01-M0-N0", "R01-M0-N1", "R01-M0-N2"], "t": [T0 - 1700, T0, T0 + 1],
                        "a_cat": ["config_state"] * 3})
    stat = {"cases": 10, "hits": 9, "hit_rate": 0.9, "median_delay_s": 5.0, "own_line_is_alert_share": 0.0}
    rep = {"status": "experimental", "keep_rule": "r", "periods": {"val": {"from": T0 - 10 ** 6}},
           "kept": [{"a_category": "config_state", "b_alert": "KERNRTSP", "train": stat, "val": stat, "test": stat}]}
    monkeypatch.setattr(store, "_pattern_triggers", lambda: tab)
    monkeypatch.setattr(store, "_pattern_report", lambda: rep)
    w = store.pattern_warnings("bgl", T0)
    assert w["available"] and [x["node"] for x in w["warnings"]] == ["R01-M0-N1", "R01-M0-N0"]
    assert all(x["seen_at"] <= T0 for x in w["warnings"])
    assert [x["node"] for x in store.pattern_warnings("bgl", T0 + 200)["warnings"]] == ["R01-M0-N2", "R01-M0-N1"]
    assert not store.pattern_warnings("bgl", T0 - 2 * 10 ** 6)["available"]


@pytest.mark.skipif(not P.REPORT_PATH.exists(), reason="pattern report not built")
def test_kept_pairs_meet_the_rule():
    rep = json.loads(P.REPORT_PATH.read_text(encoding="utf-8"))
    for pair in rep["kept"]:
        assert pair["train"]["hits"] >= P.MIN_TRAIN_CASES
        assert pair["val"]["cases"] >= P.MIN_VAL_CASES and pair["val"]["hit_rate"] >= P.MIN_VAL_HIT_RATE


@pytest.mark.skipif(not P.TRIGGERS_PATH.exists(), reason="pattern trigger table not built")
def test_trigger_table_has_no_label_column():
    tab = pl.read_parquet(P.TRIGGERS_PATH)
    assert set(tab.columns) == {"node", "t", "a_cat"}
    assert np.all(np.diff(tab["t"].to_numpy()) >= 0)
