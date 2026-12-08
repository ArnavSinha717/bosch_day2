"""Pattern warnings for BGL: "error category A on a node, then alert type B on the same node within 30 minutes".

Reads the per-line events and the template table. A case is the first error-like line of category A on a node after
at least 30 minutes without one; it holds when an alert line of type B follows on that node within 30 minutes.
Pairs are counted on the training period and kept when they have enough training cases and hold at least half the
time on validation; test is measured afterwards and is the hit rate shown. Writes the report
reports/patterns_bgl.json and the label-free trigger table ui/bgl_pattern_triggers.parquet (every case of a kept
category A from the start of validation), which the dashboard filters at the replay time.

Run: python -m lp2.patterns
"""
from __future__ import annotations

import argparse
import json
import time

from . import common as C
from .noderisk import ERROR_LEVELS, LEVEL_RE, NODE_RE

SYSTEM = "bgl"
WINDOW_S = 30 * 60          # the brief's window: an alert within 30 minutes of the error is a warning worth giving
MIN_TRAIN_CASES = 20        # the brief's rule: a pair needs at least 20 cases that held on training
MIN_VAL_HIT_RATE = 0.5      # the brief's rule: it must hold at least half the time on validation
MIN_VAL_CASES = 5           # a validation hit rate from fewer cases than this is too noisy to keep a pair on

UI = C.OUT / "ui"
REPORT_PATH = C.REPORTS / "patterns_bgl.json"
TRIGGERS_PATH = UI / "bgl_pattern_triggers.parquet"


def cases_sql(ev: str, tp: str) -> str:
    """One row per case: node, time, category A, and whether its own line was an alert (reference only)."""
    levels = ", ".join(f"'{x}'" for x in ERROR_LEVELS)
    return f"""
        WITH errors AS (
            SELECT e.node, e.ts, e.line_no, t.category AS a_cat, e.label IS NOT NULL AS own_line_is_alert
            FROM {ev} e JOIN {tp} t USING (tpl)
            WHERE regexp_matches(e.node, '{NODE_RE}')
              AND (t.lexsev >= 2 OR regexp_extract(t.template, '{LEVEL_RE}', 1) IN ({levels}))),
        ordered AS (
            SELECT *, lag(ts) OVER (PARTITION BY node, a_cat ORDER BY ts, line_no) AS previous_ts FROM errors)
        SELECT node, ts AS t, a_cat, own_line_is_alert FROM ordered
        WHERE previous_ts IS NULL OR ts - previous_ts > {WINDOW_S}"""


def follow_ups_sql(ev: str) -> str:
    """For every case and alert type B: the delay to the first B alert on the same node within the window."""
    return f"""
        SELECT c.node, c.t, c.a_cat, a.label AS b_label, min(a.ts - c.t) AS delay_s
        FROM cases c JOIN (SELECT node, ts, label FROM {ev} WHERE label IS NOT NULL) a
          ON a.node = c.node AND a.ts > c.t AND a.ts <= c.t + {WINDOW_S}
        GROUP BY 1, 2, 3, 4"""


def period_bounds(system: str, last_ts: int) -> dict:
    """Per period: cases start in [lo, hi) and their 30-minute window must end before the next period starts."""
    split_bins = json.loads((C.REPORTS / f"features_{system}.json").read_text(encoding="utf-8"))["split_bins"]
    lo = {s: split_bins[s][0] * C.BIN_S for s in split_bins}
    hi = {s: (split_bins[s][1] + 1) * C.BIN_S for s in split_bins}
    reach = {"train": lo["val"], "val": lo["test"], "test": last_ts}
    return {s: {"from": int(lo[s]), "to": int(hi[s]), "window_must_end_by": int(reach[s])} for s in ("train", "val", "test")}


def period_case(bounds: dict) -> str:
    """SQL expression naming the period of a case at time t (NULL when its window crosses into the next period)."""
    arms = [f"WHEN t >= {b['from']} AND t < {b['to']} AND t + {WINDOW_S} <= {b['window_must_end_by']} THEN '{s}'"
            for s, b in bounds.items()]
    return "CASE " + " ".join(arms) + " END"


def pair_stats(con, bounds: dict) -> dict:
    """Per (A, B) and period: cases of A, cases followed by B, hit rate and median delay of the hits. Every pair
    with a follow-up in any period gets every period, with zero hits where B never followed."""
    period = period_case(bounds)
    case_rows = con.execute(f"""
        SELECT a_cat, {period} AS period, count(*), avg(own_line_is_alert::INT) FROM cases
        GROUP BY 1, 2 HAVING period IS NOT NULL""").fetchall()
    cases = {(a_cat, name): (int(n), float(own)) for a_cat, name, n, own in case_rows}
    hit_rows = con.execute(f"""
        SELECT a_cat, b_label, {period} AS period, count(*), median(delay_s) FROM follow_ups
        GROUP BY 1, 2, 3 HAVING period IS NOT NULL""").fetchall()
    hits = {(a_cat, b_label, name): (int(n), float(delay)) for a_cat, b_label, name, n, delay in hit_rows}
    stats: dict = {}
    for a_cat, b_label in sorted({(a, b) for a, b, _ in hits}):
        for name in bounds:
            n_cases, own_share = cases.get((a_cat, name), (0, None))
            n_hits, median_delay_s = hits.get((a_cat, b_label, name), (0, None))
            stats.setdefault((a_cat, b_label), {})[name] = {
                "cases": n_cases, "hits": n_hits, "hit_rate": round(n_hits / n_cases, 4) if n_cases else None,
                "median_delay_s": None if median_delay_s is None else round(median_delay_s, 1),
                "own_line_is_alert_share": None if own_share is None else round(own_share, 4)}
    return stats


def keep(per_period: dict) -> bool:
    """The brief's rule, with a minimum number of validation cases."""
    train, val = per_period["train"], per_period["val"]
    return (train["hits"] >= MIN_TRAIN_CASES and val["cases"] >= MIN_VAL_CASES
            and val["hit_rate"] >= MIN_VAL_HIT_RATE)


def describe(pair: tuple[str, str], per_period: dict) -> dict:
    """A pair as stored in the report, with every period's numbers."""
    return {"a_category": pair[0], "b_alert": pair[1], **per_period}


def run(system: str = SYSTEM) -> dict:
    """Count, keep and measure the pairs, then write the report and the trigger table."""
    if system != SYSTEM:
        raise SystemExit("pattern warnings are built for BGL only")
    started = time.time()
    con = C.duck(4.0)
    ev = f"read_parquet('{C.events_glob(system)}')"
    tp = f"read_parquet('{(C.TEMPLATES / f'{system}.parquet').as_posix()}')"
    con.execute(f"CREATE TEMP TABLE cases AS {cases_sql(ev, tp)}")
    con.execute(f"CREATE TEMP TABLE follow_ups AS {follow_ups_sql(ev)}")
    last_ts = int(con.execute(f"SELECT max(ts) FROM {ev}").fetchone()[0])
    bounds = period_bounds(system, last_ts)
    stats = pair_stats(con, bounds)
    candidates = {p: s for p, s in stats.items() if s["train"]["hits"] >= MIN_TRAIN_CASES}
    kept = sorted((describe(p, s) for p, s in candidates.items() if keep(s)),
                  key=lambda x: (-x["val"]["hit_rate"], x["a_category"], x["b_alert"]))
    kept_categories = sorted({x["a_category"] for x in kept})

    UI.mkdir(parents=True, exist_ok=True)
    category_list = ", ".join(f"'{c}'" for c in kept_categories) or "NULL"
    triggers = con.sql(f"""
        SELECT node, t, a_cat FROM cases WHERE a_cat IN ({category_list}) AND t >= {bounds['val']['from']}
        ORDER BY t, node, a_cat""").pl()
    triggers.write_parquet(TRIGGERS_PATH)
    con.close()

    report = {
        "system": system,
        "status": "experimental",
        "question": "when error category A appears on a node, how often does alert type B follow on that node "
                    "within 30 minutes, and how soon?",
        "case_rule": "a case is the first error-like line of category A on a node after at least 30 minutes without "
                     "one; error-like as in lp2.noderisk (message words or BGL level field); categories from the "
                     "template table, so no label is read to find a case",
        "holds_rule": "an alert line of type B (benchmark label) on the same node in (t, t + 30 min]",
        "keep_rule": f"at least {MIN_TRAIN_CASES} cases that held on training, and on validation at least "
                     f"{MIN_VAL_CASES} cases and a hit rate of at least {MIN_VAL_HIT_RATE:.0%}; test is measured "
                     "afterwards and is the hit rate shown",
        "periods": bounds,
        "pairs_with_enough_training_cases": len(candidates),
        "kept": kept,
        "candidates": [describe(p, s) for p, s in sorted(candidates.items())],
        "triggers_table": {"path": f"ui/{TRIGGERS_PATH.name}", "rows": int(triggers.height),
                           "columns": triggers.columns, "label_columns": [], "categories": kept_categories},
        "notes": [
            "own_line_is_alert_share is a reference only (it reads labels): the share of cases whose own line was "
            "already an alert line, in which case the warning comes after an incident has started",
            "the validation hit rate chose the pairs, so it is optimistic; the test hit rate was not used for any "
            "choice",
        ],
        "seconds": round(time.time() - started, 1),
    }
    C.write_json(REPORT_PATH, report)
    C.log(f"patterns {system}: {len(candidates)} pairs with >= {MIN_TRAIN_CASES} training cases, {len(kept)} kept; "
          f"{triggers.height:,} trigger rows ({report['seconds']}s)")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", nargs="?", default=SYSTEM)
    run(parser.parse_args().system)
