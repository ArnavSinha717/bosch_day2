"""Precomputed, read-only tables for the Day 2 dashboard (written to data/day2/ui/).

    python -m lp2.uidata activity bgl thunderbird     # per-5-min line counts by severity and category
    python -m lp2.uidata streams  bgl thunderbird     # C3 streams per (category, entity) + per-bin counts
    python -m lp2.uidata folds    bgl thunderbird     # fold-consistent forecast replay + saved fold models
    python -m lp2.uidata rawlines bgl thunderbird     # raw text of the source lines the UI links to

Why `folds`: the rolling evaluation trained one model per test block but did not keep them, while the risk card in
`serve.py` uses a different (final) model. For the dashboard every forecast point, threshold, tier and Shapley
explanation must come from the same model. This retrains the M5s (LightGBM, universal + semantic features) model
of each rolling fold exactly as `experiments.run_rolling` does (same folds, seeds, early stopping), keeps each fold
model with its Platt calibrator and validation thresholds, and writes the replay from those models. The pooled
results are compared with the published rolling numbers (`check` in the meta file).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

from . import common as C

UI = C.OUT / "ui"
FOLDS = C.MODELS / "folds"
MODEL = "M5s_lgbm_US"
HORIZONS = (30, 60, 120, 360)
BUDGETS = (0.5, 1.0, 2.0)
TIER_BUDGETS = {"High": 0.5, "Medium": 2.0}
ALARM_BUDGET = 1.0


def _paths():
    UI.mkdir(parents=True, exist_ok=True)
    FOLDS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- activity
def activity(system: str) -> None:
    import polars as pl
    _paths()
    con = C.duck(4.0)
    tp = (C.TEMPLATES / f"{system}.parquet").as_posix()
    tb = (C.BINS / f"{system}_tpl.parquet").as_posix()
    cats = sorted(pl.read_parquet(tp, columns=["category"])["category"].unique().to_list())
    cat_cols = ", ".join(f"sum(CASE WHEN t.category = '{c}' THEN b.n ELSE 0 END)::INT AS \"cat_{c}\"" for c in cats)
    df = con.sql(f"""SELECT b.bin, sum(b.n)::INT AS total,
                        sum(CASE WHEN t.lexsev >= 1 THEN b.n ELSE 0 END)::INT AS warn,
                        sum(CASE WHEN t.lexsev >= 2 THEN b.n ELSE 0 END)::INT AS err,
                        sum(CASE WHEN t.lexsev >= 3 THEN b.n ELSE 0 END)::INT AS fatal, {cat_cols}
                     FROM read_parquet('{tb}') b JOIN read_parquet('{tp}') t USING (tpl)
                     GROUP BY b.bin ORDER BY b.bin""").pl()
    st = pl.read_parquet(C.BINS / f"{system}_stats.parquet").select("bin", "nodes", "err_nodes", "alerts", "alert_nodes")
    df = df.join(st, on="bin", how="left").fill_null(0).sort("bin")
    df.write_parquet(UI / f"{system}_activity.parquet")
    C.log(f"activity {system}: {df.height} bins, {len(cats)} categories")


# ---------------------------------------------------------------- streams
def streams(system: str) -> None:
    """Every error-like line (minus chronic background, as in correlate.py) -> streams per (category, entity)."""
    import polars as pl
    from .correlate import BURST_X, CHRONIC_DAYS, ENTITY, GAP
    from .groups import codes, merge
    _paths()
    t0 = time.time()
    con = C.duck(6.0)
    ev = f"read_parquet('{C.events_glob(system)}')"
    tp = f"read_parquet('{(C.TEMPLATES / f'{system}.parquet').as_posix()}')"
    tbp = (C.BINS / f"{system}_tpl.parquet").as_posix()
    con.execute(f"""CREATE TEMP TABLE chronic AS
        WITH b AS (SELECT bin, tpl, n FROM read_parquet('{tbp}')),
             nd AS (SELECT count(DISTINCT bin * {C.BIN_S} // 86400) AS days FROM b)
        SELECT tpl, median(n) AS med FROM b, nd GROUP BY tpl, nd.days
        HAVING count(DISTINCT bin * {C.BIN_S} // 86400) >= {CHRONIC_DAYS} * nd.days""")
    con.execute(f"""CREATE TEMP TABLE burst AS
        SELECT b.bin, b.tpl FROM read_parquet('{tbp}') b JOIN chronic c USING (tpl) WHERE b.n >= {BURST_X} * c.med""")
    con.execute(f"""CREATE TEMP TABLE x AS
        SELECT e.ts, e.line_no, coalesce({ENTITY[system]}, '') AS entity, t.category, e.tpl
        FROM {ev} e JOIN {tp} t USING (tpl)
        LEFT JOIN chronic c ON c.tpl = e.tpl
        LEFT JOIN burst bu ON bu.tpl = e.tpl AND bu.bin = e.ts // {C.BIN_S}
        WHERE t.lexsev >= 2 AND (c.tpl IS NULL OR bu.tpl IS NOT NULL)""")
    n_lines = con.execute("SELECT count(*) FROM x").fetchall()[0][0]
    C.log(f"streams {system}: {n_lines:,} error-like lines ({time.time() - t0:.0f}s)")
    con.execute(f"""CREATE TEMP TABLE y AS
        SELECT *, sum(nw) OVER (PARTITION BY category, entity ORDER BY ts, line_no ROWS UNBOUNDED PRECEDING) AS k
        FROM (SELECT *, CASE WHEN ts - lag(ts) OVER (PARTITION BY category, entity ORDER BY ts, line_no) <= {GAP}
                             THEN 0 ELSE 1 END AS nw FROM x)""")
    con.execute("DROP TABLE x")
    con.execute(f"""CREATE TEMP TABLE sbt AS
        SELECT category, entity, k, ts // {C.BIN_S} AS bin, tpl, count(*) AS n, min(line_no) AS fl,
               min(ts) AS t0, max(ts) AS t1 FROM y GROUP BY ALL""")
    con.execute("DROP TABLE y")
    sb = con.sql("""SELECT category, entity, k, bin, sum(n)::INT AS n, min(fl) AS first_line,
                           arg_max(tpl, n) AS tpl, min(t0) AS t0, max(t1) AS t1
                    FROM sbt GROUP BY category, entity, k, bin""").pl()
    top = con.sql("""SELECT category, entity, k, arg_max(tpl, s) AS tpl
                     FROM (SELECT category, entity, k, tpl, sum(n) AS s FROM sbt GROUP BY ALL) GROUP BY ALL""").pl()
    con.close()
    st = (sb.group_by(["category", "entity", "k"])
            .agg(pl.col("t0").min().alias("start"), pl.col("t1").max().alias("end"), pl.col("n").sum().alias("lines"),
                 pl.col("first_line").min().alias("first_line"), pl.len().alias("bins"))
            .join(top, on=["category", "entity", "k"], how="left")
            .sort(["start", "category", "entity", "k"])
            .with_row_index("sid"))
    sev = pl.read_parquet(C.TEMPLATES / f"{system}.parquet").select("tpl", "lexsev")
    st = st.join(sev, on="tpl", how="left").sort("sid")
    sb = (sb.join(st.select("category", "entity", "k", "sid"), on=["category", "entity", "k"])
            .select(pl.col("sid").cast(pl.Int32), pl.col("bin").cast(pl.Int32), "n", "first_line", "tpl", "t0", "t1")
            .sort(["sid", "bin"]))
    st = st.select(pl.col("sid").cast(pl.Int32), "entity", "category", "start", "end", pl.col("lines").cast(pl.Int64),
                   "first_line", "tpl", pl.col("lexsev").cast(pl.Int8), pl.col("bins").cast(pl.Int32))
    st.write_parquet(UI / f"{system}_streams.parquet")
    sb.write_parquet(UI / f"{system}_streambins.parquet", row_group_size=200_000)
    # consistency with the published correlation run (same window as correlation_<system>.json)
    rep = json.loads((C.REPORTS / f"correlation_{system}.json").read_text(encoding="utf-8"))
    lo = -np.inf if rep.get("last_days") is None else int(st["end"].max()) - int(rep["last_days"] * 86400)
    w = st.filter(pl.col("start") >= lo)
    comp, _ = merge(w["start"].to_numpy(), w["end"].to_numpy(), codes(w["category"].to_list()),
                    codes(w["entity"].to_list()))
    check = {"streams": st.height, "stream_bins": sb.height, "error_like_lines": int(n_lines),
             "groups_in_report_window": int(comp.max() + 1) if comp.size else 0,
             "groups_in_report": rep["methods"]["C3_correlated"]["incidents"],
             "report_window_days": rep.get("last_days"), "seconds": round(time.time() - t0)}
    C.write_json(UI / f"{system}_streams_meta.json", check)
    C.log(f"streams {system}: {check}")


# ---------------------------------------------------------------- fold-consistent forecast replay
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(art: dict, raw) -> np.ndarray:
    raw = np.atleast_1d(np.asarray(raw, dtype=float))
    if art["platt"] is None:
        return np.full(raw.size, art["base_rate"])
    return art["platt"].predict_proba(_logit(raw)[:, None])[:, 1]


def tier_of(art: dict, raw: float) -> str:
    if raw >= art["thr"][TIER_BUDGETS["High"]]:
        return "High"
    if raw >= art["thr"][TIER_BUDGETS["Medium"]]:
        return "Medium"
    return "Low"


def fold_path(system: str, H: int, k: int):
    return FOLDS / f"{system}_{MODEL}_H{H}_f{k}.pkl"


def _onset_rows(system: str, lo: int, hi: int) -> list[dict]:
    import polars as pl
    inc = pl.read_parquet(C.FEATURES / f"{system}_incidents.parquet").filter(pl.col("significant"))
    alerts = pl.read_parquet(C.BINS / f"{system}_alerts.parquet").sort(["ts", "line_no"])
    a_ts, lab, ln = alerts["ts"].to_numpy(), alerts["label"].to_list(), alerts["line_no"].to_numpy()
    rows = []
    for r in inc.filter((pl.col("start") >= lo) & (pl.col("start") < hi)).iter_rows(named=True):
        k = int(np.searchsorted(a_ts, r["start"]))
        rows.append({"onset": int(r["start"]), "end": int(r["end"]), "lines": int(r["lines"]), "label": lab[k],
                     "first_line_no": int(ln[k])})
    return rows


def folds(system: str, horizons=HORIZONS) -> None:
    import polars as pl
    from sklearn.linear_model import LogisticRegression
    from . import metrics as Mx
    from .data import SemPCA, SysData, matrix
    from .experiments import _ons, rolling_folds
    from .models import LEARNED, fit
    _paths()
    d = SysData.load(system)
    kind, fs = LEARNED[MODEL]
    fl = rolling_folds(d)
    rep_path = C.REPORTS / f"pred_rolling_{system}.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    for H in horizons:
        H_s = H * 60
        cols = {"e": [], "fold": [], "raw": [], "prob": [], "tier": [], "alarm": [], "y": []}
        meta = {"system": system, "model": MODEL, "horizon_min": H, "folds": [], "alarm_budget_per_day": ALARM_BUDGET,
                "tier_budgets_per_day": TIER_BUDGETS}
        for k, (tr, va, te, win) in enumerate(fl):
            t0 = time.time()
            pca = SemPCA(d, tr)
            (Xtr, names), (Xva, _), (Xte, _) = (matrix(d, fs, ix, pca) for ix in (tr, va, te))
            y_tr, y_va, y_te = d.y(H, tr), d.y(H, va), d.y(H, te)
            m = fit(kind, Xtr, y_tr, Xva, y_va, names, seeds=(0, 1))
            sv, st = m.predict(Xva), m.predict(Xte)
            e_va = d.e(va)
            days_va = (win["val"][1] - win["val"][0]) / 86400
            ons_va = _ons(d, *win["val"])
            thr = {b: float(Mx.threshold_for_budget(e_va, y_va, sv, ons_va, H_s, days_va, b)) for b in BUDGETS}
            platt = None if y_va.min() == y_va.max() else LogisticRegression(C=1.0).fit(_logit(sv)[:, None], y_va)
            art = {"system": system, "model": MODEL, "H": H, "fold": k, "fs": fs, "names": names, "pca": pca,
                   "est": m, "platt": platt, "base_rate": float(y_va.mean()), "thr": thr,
                   "train": [int(d.e(tr).min()), int(d.e(tr).max())], "val": list(win["val"]), "test": list(win["test"])}
            with open(fold_path(system, H, k), "wb") as f:
                pickle.dump(art, f)
            p = calibrate(art, st)
            cols["e"].append(d.e(te))
            cols["fold"].append(np.full(te.size, k, np.int8))
            cols["raw"].append(st)
            cols["prob"].append(p)
            cols["tier"].append(np.array([tier_of(art, s) for s in st]))
            cols["alarm"].append(st >= thr[ALARM_BUDGET])
            cols["y"].append(y_te)
            meta["folds"].append({"fold": k, "train": art["train"], "val": art["val"], "test": art["test"],
                                  "train_samples": int(tr.size), "val_samples": int(va.size), "test_samples": int(te.size),
                                  "thr_raw": {str(b): v for b, v in thr.items()},
                                  "thr_prob": {str(b): float(calibrate(art, v)[0]) for b, v in thr.items()},
                                  "best_iterations": m.best_iters})
            C.log(f"folds {system} H={H} fold {k}: {time.time() - t0:.0f}s thr={thr}")
        cat = {c: np.concatenate(v) for c, v in cols.items()}
        df = pl.DataFrame({"e": cat["e"].astype(np.int64), "fold": cat["fold"], "raw": cat["raw"].astype(np.float64),
                           "prob": cat["prob"].astype(np.float32), "tier": cat["tier"], "alarm": cat["alarm"],
                           "y": cat["y"].astype(np.int8)})
        df.write_parquet(UI / f"{system}_replay_H{H}.parquet")
        ons_all = np.concatenate([_ons(d, *w["test"]) for *_, w in fl])
        days = sum((w["test"][1] - w["test"][0]) / 86400 for *_, w in fl)
        e, y, al = cat["e"], cat["y"], cat["alarm"]
        res = Mx.at_alarm(e, y, al, ons_all, H_s, days)
        res["ap"] = Mx.ranking(y, cat["prob"])["ap"]
        published = rep.get("horizons", {}).get(str(H), {}).get(MODEL)
        meta["check"] = {"this_replay": {k2: res[k2] for k2 in ("ap", "recall", "false_alarms_per_day", "median_lead_min",
                                                               "onsets", "detected")},
                         "published_rolling": None if not published else {
                             "ap": published["ranking"]["ap"], "recall": published["at_budget"]["1.0"]["recall"],
                             "false_alarms_per_day": published["at_budget"]["1.0"]["false_alarms_per_day"],
                             "median_lead_min": published["at_budget"]["1.0"]["median_lead_min"]},
                         "note": "published AP uses isotonic calibration per fold; this replay uses Platt (same ranking "
                                 "within a fold, so alarms and recall match when retraining reproduces the scores)"}
        meta["onsets"] = _onset_rows(system, int(fl[0][3]["test"][0]), int(fl[-1][3]["test"][1]))
        meta["cases"] = _cases(e, y, al, meta["onsets"], H_s)
        meta["window"] = [int(fl[0][3]["test"][0]), int(fl[-1][3]["test"][1])]
        C.write_json(UI / f"{system}_replay_H{H}_meta.json", meta)
        C.log(f"folds {system} H={H}: {meta['check']}")


def _cases(e, y, alarm, onsets, H_s) -> dict:
    """Warned (first qualifying alarm 30 min..H before onset), missed, and false-alarm episodes."""
    from .metrics import episodes
    ae = e[alarm]
    warned, missed = [], []
    for o in onsets:
        t = o["onset"]
        lo, hi = np.searchsorted(ae, t - H_s, "left"), np.searchsorted(ae, t, "left")
        predictable = bool(np.searchsorted(e, t, "left") > np.searchsorted(e, t - H_s, "left"))
        if hi > lo:
            warned.append({**o, "first_alarm": int(ae[lo]), "lead_min": round((t - int(ae[lo])) / 60, 1)})
        else:
            missed.append({**o, "predictable": predictable})
    fa = []
    for ep in episodes(e, alarm):
        if not y[ep].any():
            fa.append({"start": int(e[ep[0]]), "end": int(e[ep[-1]]), "samples": int(ep.size)})
    return {"warned": warned, "missed": missed, "false_alarm_episodes": fa}


# ---------------------------------------------------------------- raw lines
def rawlines(system: str, max_stream_bins: int = 3_000_000) -> None:
    """Raw text for every line number the UI links to: each stream's first line, each stream-bin's first line
    (when there are not too many), each template's first line, and each labelled-incident onset line."""
    import polars as pl
    from .ingest import _blocks
    _paths()
    t0 = time.time()
    need = [pl.read_parquet(UI / f"{system}_streams.parquet", columns=["first_line"])["first_line"].to_numpy(),
            pl.read_parquet(C.TEMPLATES / f"{system}.parquet", columns=["first_line"])["first_line"].to_numpy()]
    sbp = UI / f"{system}_streambins.parquet"
    n_sb = pl.scan_parquet(sbp).select(pl.len()).collect().item()
    if n_sb <= max_stream_bins:
        need.append(pl.read_parquet(sbp, columns=["first_line"])["first_line"].to_numpy())
    for H in HORIZONS:
        mp = UI / f"{system}_replay_H{H}_meta.json"
        if mp.exists():
            need.append(np.array([o["first_line_no"] for o in json.loads(mp.read_text(encoding="utf-8"))["onsets"]],
                                 dtype=np.int64))
    need = np.unique(np.concatenate(need).astype(np.int64))
    out_no, out_tx = [], []
    for _chunk, first, body in _blocks(system, None):
        n = body.count(b"\n")
        lo, hi = np.searchsorted(need, first), np.searchsorted(need, first + n + 64)
        if hi <= lo:
            continue
        lines = body.decode("utf-8", "replace").splitlines()
        for ln in need[lo:hi]:
            i = int(ln - first)
            if 0 <= i < len(lines):
                out_no.append(int(ln))
                out_tx.append(lines[i][:800])
    pl.DataFrame({"line_no": out_no, "text": out_tx}).unique("line_no").sort("line_no").write_parquet(
        UI / f"{system}_rawlines.parquet")
    C.log(f"rawlines {system}: {len(out_no):,} of {need.size:,} lines ({time.time() - t0:.0f}s, "
          f"stream bins {'included' if n_sb <= max_stream_bins else 'skipped: ' + str(n_sb)})")


DETECTORS = ("D0_error_ratio", "D1_novelty", "D2_iforest_stat", "D3_iforest_sem", "D4_knn_sem",
             "D5_iforest_sem_normal_only", "D6_knn_stat_sem_normal_only")


def detectors(system: str) -> None:
    """Score every active bin with the label-free detectors of lp2.detect (same features, same training fit and
    seeds), so the dashboard can mark anomalies over the whole replay. Threshold per detector: the 95th percentile
    of its scores on the training bins (label-free; ~5% of normal-period bins flagged). Checks that the test-period
    scores equal the published ones in data/day2/models/detect_<system>.npz."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors
    import polars as pl
    t0 = time.time()
    z = np.load(C.FEATURES / f"{system}_perbin.npz")
    stat, names, b0 = z["stat"].astype(np.float32), list(z["stat_names"]), int(z["b0"])
    sem, err = z["sem"].astype(np.float32), z["err"].astype(np.float32)
    st = pl.read_parquet(C.BINS / f"{system}_stats.parquet")
    nb = stat.shape[0]
    alerts = np.zeros(nb)
    alerts[st["bin"].to_numpy() - b0] = st["alerts"].to_numpy()
    active = np.zeros(nb, bool)
    active[st["bin"].to_numpy() - b0] = True
    info = json.loads((C.REPORTS / f"features_{system}.json").read_text(encoding="utf-8"))
    tr_end = info["split_bins"]["train"][1] - b0
    te_start = info["split_bins"]["test"][0] - b0
    t = np.arange(nb)
    tr = np.flatnonzero(active & (t >= 288) & (t < tr_end))
    te = np.flatnonzero(active & (t >= te_start))
    al = np.flatnonzero(active)
    X = np.nan_to_num(stat, nan=0.0, posinf=10, neginf=-10)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd
    pe = PCA(16, random_state=0).fit(sem[tr])
    pr = PCA(16, random_state=0).fit(err[tr])
    S = np.hstack([pe.transform(sem), pr.transform(err)])
    XS = np.hstack([Xs, S / (S[tr].std(0) + 1e-6)])
    out = {"D0_error_ratio": X[al, names.index("lr_sev2")] + X[al, names.index("lr_sev3")],
           "D1_novelty": X[al, names.index("novel")]}
    f2 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(Xs[tr])
    out["D2_iforest_stat"] = -f2.score_samples(Xs[al])
    f3 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(XS[tr])
    out["D3_iforest_sem"] = -f3.score_samples(XS[al])
    trn = tr[alerts[tr] == 0]
    f5 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(XS[trn])
    out["D5_iforest_sem_normal_only"] = -f5.score_samples(XS[al])
    subn = trn if trn.size <= 20000 else np.random.default_rng(0).choice(trn, 20000, replace=False)
    out["D6_knn_stat_sem_normal_only"] = NearestNeighbors(n_neighbors=10).fit(XS[subn]).kneighbors(XS[al])[0].mean(1)
    sub = tr if tr.size <= 20000 else np.random.default_rng(0).choice(tr, 20000, replace=False)
    out["D4_knn_sem"] = NearestNeighbors(n_neighbors=10).fit(S[sub]).kneighbors(S[al])[0].mean(1)
    out = {k: np.nan_to_num(v).astype(np.float64) for k, v in out.items()}
    pub = np.load(C.MODELS / f"detect_{system}.npz")
    pos = np.searchsorted(al, te)
    in_tr = np.isin(al, tr)
    meta = {"system": system, "bins": int(al.size), "train": [int(tr[0] + b0) * C.BIN_S, int(tr[-1] + b0) * C.BIN_S + C.BIN_S],
            "test": [int(te[0] + b0) * C.BIN_S, int(te[-1] + b0) * C.BIN_S + C.BIN_S], "detectors": {},
            "rule": "anomaly = score at or above the 95th percentile of the detector's scores on the training bins"}
    for k in DETECTORS:
        thr = float(np.percentile(out[k][in_tr], 95))
        meta["detectors"][k] = {"threshold": thr, "flag_rate_all": round(float((out[k] >= thr).mean()), 4),
                                "test_matches_published": bool(np.allclose(out[k][pos], np.nan_to_num(pub[k]), rtol=1e-5, atol=1e-6))}
    pl.DataFrame({"bin": (al + b0).astype(np.int64), "alert": (alerts[al] > 0), **out}).write_parquet(
        UI / f"{system}_detect.parquet")
    (UI / f"{system}_detect_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    C.log(f"detectors {system}: {al.size:,} bins, match {[v['test_matches_published'] for v in meta['detectors'].values()]} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["activity", "streams", "folds", "rawlines", "detectors"])
    ap.add_argument("systems", nargs="*", default=list(C.SYSTEMS))
    ap.add_argument("--horizons", type=int, nargs="*", default=list(HORIZONS))
    a = ap.parse_args()
    for s in a.systems:
        if a.what == "folds":
            folds(s, a.horizons)
        else:
            globals()[a.what](s)
