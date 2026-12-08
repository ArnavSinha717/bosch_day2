"""Correlate error events into incidents and build incident timelines, without using labels.

    python -m lp2.correlate bgl thunderbird

Input: every line whose template reads as error-like or worse (lexical severity >= 2), minus chronic templates
(present on >= 30% of active days: background noise such as Thunderbird's "Lost timer tick").
Grouping methods (all with a 30-minute gap rule):
    C0_time           one stream: a new incident whenever 30 min pass without an error line
    C1_time_category  separate streams per universal category
    C2_time_entity    separate streams per entity (BGL midplane, e.g. R02-M1; Thunderbird node)
    C3_correlated     streams per (category, entity), then merged (union-find) when they overlap in time on the
                      same entity, or are the same category starting within 5 min of each other on different
                      entities. Links a memory error on R02-M1 with a kernel interrupt on R02-M1, and the same
                      failure hitting R02-M1 and R03-M0 at once.
Scored against the labelled alert bursts (labels only used for scoring):
    purity          per incident, share of its alert lines carrying its most common alert label (weighted by lines)
    fragmentation   for each labelled significant incident, number of our incidents its alert lines fall into
    compression     error lines per incident
    alert coverage  share of alert lines that the severity filter keeps at all
Also writes the 300 largest correlated incidents with their timeline for the dashboard.
"""
from __future__ import annotations

import sys

import numpy as np

from . import common as C
from .features import incidents as label_bursts

ENTITY = {"bgl": "regexp_extract(node, '^(R[0-9A-Z]+-M[0-9])', 1)", "thunderbird": "node"}
GAP = 1800
ONSET_S = 300          # cross-entity merge only for clusters that start within 5 minutes of each other
CHRONIC_DAYS = 0.3     # templates present on >= 30% of active days are "chronic" (background)
BURST_X = 3            # a chronic template counts only in bins where it reaches 3x its median per-bin count


def _streams(ts: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Cluster id per row: rows sorted by (key, ts); new cluster on key change or gap > GAP."""
    order = np.lexsort((ts, key))
    k, t = key[order], ts[order]
    new = np.r_[True, (k[1:] != k[:-1]) | (np.diff(t) > GAP)]
    cid = np.empty(ts.size, np.int64)
    cid[order] = np.cumsum(new) - 1
    return cid


def _merge(cid, ts, cat, ent) -> np.ndarray:
    """Union clusters that overlap in time (within GAP) and share category or entity."""
    n = cid.max() + 1
    start = np.full(n, np.iinfo(np.int64).max)
    end = np.full(n, np.iinfo(np.int64).min)
    np.minimum.at(start, cid, ts)
    np.maximum.at(end, cid, ts)
    c_cat = np.zeros(n, np.int64)
    c_ent = np.zeros(n, np.int64)
    c_cat[cid] = cat
    c_ent[cid] = ent
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Sweep by start time. All still-active clusters of one category (or one entity) are already in one
    # component (each was joined to the others when it arrived), so joining the new cluster to the
    # latest-ending active cluster per shared category and per shared entity is enough: O(n).
    # Same entity: join the latest-ending active cluster of that entity (all active ones are already joined).
    # Same category on other entities: join only if it *started* within ONSET_S of the latest-starting cluster
    # of that category (a shared event hitting many nodes at once), so that background streams do not chain
    # everything together.
    last_ent: dict[int, int] = {}
    last_cat: dict[int, int] = {}
    for c in np.argsort(start, kind="stable"):
        a = last_ent.get(c_ent[c])
        if a is not None and end[a] + GAP >= start[c]:
            union(a, c)
        if a is None or end[c] > end[a]:
            last_ent[c_ent[c]] = c
        b = last_cat.get(c_cat[c])
        if b is not None and start[c] - start[b] <= ONSET_S:
            union(b, c)
        last_cat[c_cat[c]] = c
    roots = np.array([find(i) for i in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    return comp[cid]


def run(system: str, last_days: float | None = None) -> dict:
    """last_days limits the run to the final N days of the log (Thunderbird has 40 M error-like lines)."""
    import polars as pl
    con = C.duck(5.0)
    ev = f"read_parquet('{C.events_glob(system)}')"
    tp = f"read_parquet('{(C.TEMPLATES / f'{system}.parquet').as_posix()}')"
    tbp = (C.BINS / f"{system}_tpl.parquet").as_posix()
    # Chronic templates (present on >= 30% of active days) are kept only in bins where they burst
    # (>= BURST_X times their median per-bin count); rare templates are always kept.
    con.execute(f"""CREATE TEMP TABLE chronic AS
        WITH b AS (SELECT bin, tpl, n FROM read_parquet('{tbp}')),
             nd AS (SELECT count(DISTINCT bin * {C.BIN_S} // 86400) AS days FROM b)
        SELECT tpl, median(n) AS med FROM b, nd GROUP BY tpl, nd.days
        HAVING count(DISTINCT bin * {C.BIN_S} // 86400) >= {CHRONIC_DAYS} * nd.days""")
    con.execute(f"""CREATE TEMP TABLE burst AS
        SELECT b.bin, b.tpl FROM read_parquet('{tbp}') b JOIN chronic c USING (tpl) WHERE b.n >= {BURST_X} * c.med""")
    n_chronic = con.execute("SELECT count(*) FROM chronic").fetchall()[0][0]
    df = con.sql(f"""SELECT e.ts, e.line_no, {ENTITY[system]} AS entity, e.label, e.tpl, t.category
                         FROM {ev} e JOIN {tp} t USING (tpl)
                         LEFT JOIN chronic c ON c.tpl = e.tpl
                         LEFT JOIN burst bu ON bu.tpl = e.tpl AND bu.bin = e.ts // {C.BIN_S}
                         WHERE t.lexsev >= 2 AND (c.tpl IS NULL OR bu.tpl IS NOT NULL)
                         {{win}} ORDER BY e.ts""".replace(
        "{win}", "" if last_days is None else
        f"AND e.ts >= (SELECT max(ts) FROM {ev}) - {int(last_days * 86400)}")).pl()
    t_min = int(df["ts"].min())
    all_alerts = con.execute(f"SELECT count(*) FROM {ev} WHERE label IS NOT NULL AND ts >= {t_min}").fetchall()[0][0]
    C.log(f"{system}: {df.height:,} error-like lines")
    ts = df["ts"].to_numpy()
    cat = df["category"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    ent = df["entity"].fill_null("").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    label = df["label"].to_numpy()
    is_alert = np.array([x is not None for x in label])

    # labelled significant incidents for scoring: map each alert line to its burst
    alerts = pl.read_parquet(C.BINS / f"{system}_alerts.parquet").sort(["ts", "line_no"])
    alerts = alerts.filter(pl.col("ts") >= t_min)
    bid, sig, _ = label_bursts(alerts["ts"].to_numpy())
    burst_of_line = dict(zip(alerts["line_no"].to_list(), bid.tolist()))
    sig_of_burst = {b: s for b, s in zip(bid.tolist(), sig.tolist())}
    line_burst = np.array([burst_of_line.get(int(l), -1) for l in df["line_no"].to_numpy()])

    methods = {
        "C0_time": _streams(ts, np.zeros(ts.size, np.int64)),
        "C1_time_category": _streams(ts, cat),
        "C2_time_entity": _streams(ts, ent),
    }
    base = _streams(ts, cat * (ent.max() + 1) + ent)
    methods["C3_correlated"] = _merge(base, ts, cat, ent)
    res = {"system": system, "last_days": last_days, "chronic_templates_excluded": int(n_chronic),
           "error_lines": int(df.height), "alert_lines_total": int(all_alerts),
           "alert_coverage_by_severity_filter": float(is_alert.sum() / max(all_alerts, 1)), "methods": {}}
    for name, cid in methods.items():
        n_inc = int(cid.max() + 1)
        a = is_alert
        lab = label[a]
        c = cid[a]
        pur_num = pur_den = 0
        if a.any():
            pairs = pl.DataFrame({"c": c, "lab": lab}).group_by(["c", "lab"]).len()
            top = pairs.group_by("c").agg(pl.col("len").max().alias("top"), pl.col("len").sum().alias("tot"))
            pur_num, pur_den = int(top["top"].sum()), int(top["tot"].sum())
        frag = pl.DataFrame({"b": line_burst[a], "c": c}).filter(pl.col("b") >= 0)
        frag = frag.with_columns(pl.col("b").replace_strict(sig_of_burst, default=False).alias("sig")).filter(pl.col("sig"))
        fr = frag.group_by("b").agg(pl.col("c").n_unique())["c"].to_numpy() if frag.height else np.array([np.nan])
        res["methods"][name] = {"incidents": n_inc, "lines_per_incident": float(df.height / n_inc),
                                "purity": pur_num / pur_den if pur_den else None,
                                "fragmentation_mean": float(np.nanmean(fr)), "fragmentation_median": float(np.nanmedian(fr)),
                                "significant_incidents_scored": int(len(fr))}
        st_, en_ = np.full(n_inc, np.iinfo(np.int64).max), np.full(n_inc, np.iinfo(np.int64).min)
        np.minimum.at(st_, cid, ts)
        np.maximum.at(en_, cid, ts)
        dur = (en_ - st_) / 60
        size = np.bincount(cid)
        res["methods"][name].update({"duration_min_median": float(np.median(dur)), "duration_min_p95": float(np.percentile(dur, 95)),
                                     "largest_incident_share_of_lines": float(size.max() / size.sum()),
                                     "lines_p95": float(np.percentile(size, 95))})
        C.log(f"{system} {name}: {n_inc:,} incidents, purity {res['methods'][name]['purity']}, "
              f"fragmentation {res['methods'][name]['fragmentation_mean']:.2f}")

    # timelines of the largest correlated incidents (for the dashboard / advisor)
    cid = methods["C3_correlated"]
    tdf = df.with_columns(pl.Series("incident", cid))
    tmpl = pl.read_parquet(C.TEMPLATES / f"{system}.parquet").select("tpl", "template")
    summ = (tdf.group_by("incident").agg(pl.len().alias("lines"), pl.col("ts").min().alias("start"),
                                         pl.col("ts").max().alias("end"), pl.col("entity").n_unique().alias("entities"),
                                         pl.col("category").n_unique().alias("categories"),
                                         pl.col("label").drop_nulls().mode().first().alias("alert_label"),
                                         pl.col("label").drop_nulls().len().alias("alert_lines"))
            .sort("lines", descending=True).head(300))
    keep = set(summ["incident"].to_list())
    sub = tdf.filter(pl.col("incident").is_in(list(keep)))
    steps = (sub.group_by(["incident", "tpl", "category"]).agg(pl.len().alias("n"), pl.col("ts").min().alias("first"),
                                                              pl.col("line_no").min().alias("first_line"),
                                                              pl.col("entity").n_unique().alias("entities"))
             .join(tmpl, on="tpl").sort(["incident", "first"]))
    timeline = []
    for r in summ.iter_rows(named=True):
        st = steps.filter(pl.col("incident") == r["incident"]).head(12)
        timeline.append({**r, "duration_min": (r["end"] - r["start"]) / 60,
                         "steps": [{"t_offset_min": (s["first"] - r["start"]) / 60, "category": s["category"],
                                    "template": s["template"], "lines": s["n"], "entities": s["entities"],
                                    "first_line_no": s["first_line"]} for s in st.iter_rows(named=True)]})
    C.write_json(C.REPORTS / f"incidents_{system}.json", timeline)
    C.write_json(C.REPORTS / f"correlation_{system}.json", res)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=list(C.SYSTEMS))
    ap.add_argument("--last-days", type=float, default=None)
    a = ap.parse_args()
    for s in a.systems:
        run(s, a.last_days)
