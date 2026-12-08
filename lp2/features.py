"""Prediction samples: one per 5-minute bin, features from the hour before, targets from the hour after.

    python -m lp2.features bgl thunderbird

Incident: a burst of alert lines with no gap >= 30 min inside it and at least MIN_LINES (10) lines.
Smaller bursts (half of BGL's are 1-2 machine-check lines) are not incidents. Onset = first line of an incident.
Sample at the end e of bin t (e = (t+1) * 300 s):
    eligible  no alert in (e - 30 min, e]  (we predict new incidents, not ones already running),
              at least one log line in (e - 60 min, e], 25 h of history, 60 min of future
    y_H       1 if an alert line occurs in (e, e + H]; for an eligible sample that alert is an onset.

Three feature streams (all strictly causal: only bins <= t are used):
    U  universal: per-category and per-severity counts as log ratio to the system's own trailing 24 h, growth
       over the last 15 min, shares, node spread, template novelty, entropy. No feature depends on template ids
       or on absolute volume, so the same columns mean the same thing on any system.
    S  semantic: count-weighted mean MiniLM embedding of the last hour (all lines and error-like lines),
       drift against the trailing 24 h. Raw 384-d means are saved for PCA at training time.
    P  system-specific: log counts of the 150 most frequent training-period templates.

Outputs (data/day2/features/)
    <system>_samples.parquet   bin, e, split, y5/y15/y30/y60, baseline columns, U, S-drift and P columns
    <system>_semvec.npz        emb_h1, err_h1 (n_samples x 384, float16) in sample order
    <system>_perbin.npz        per-bin sequences for neural models: stat (nb x d), sem, err (nb x 384)
    <system>_onsets.npy        onset times (unix s) of every incident
"""
from __future__ import annotations

import sys

import numpy as np

from . import common as C
from .semantic import NAMES as CATS

HOUR, Q, DAY = 12, 3, 288          # bins per hour, per 15 min, per day
QUIET = 6                          # 30 min without alerts before a sample / before an onset
HORIZONS = (15, 30, 60, 120, 360)  # minutes (360 = "risk for the next 6 hours")
MIN_LINES = 10                     # an incident = alert burst with >= 10 alert lines (smaller bursts are noise)
K_SPECIFIC = 150
SPLIT = (0.6, 0.8)                 # train | val | test boundaries as fractions of the time span
GAP = DAY                          # 1 day left out between partitions


def onsets(alert_ts: np.ndarray, quiet_s: int = QUIET * C.BIN_S) -> np.ndarray:
    """Unix times of alerts that follow >= quiet_s seconds without any alert (the first alert always counts)."""
    a = np.sort(alert_ts)
    if a.size == 0:
        return a
    keep = np.r_[True, np.diff(a) >= quiet_s]
    return a[keep]


def incidents(alert_ts: np.ndarray, quiet_s: int = QUIET * C.BIN_S, min_lines: int = MIN_LINES):
    """Group sorted alert times into bursts; return (burst id per alert, significant mask per alert, table)."""
    a = np.asarray(alert_ts)
    if a.size == 0:
        return np.zeros(0, int), np.zeros(0, bool), []
    bid = np.cumsum(np.r_[True, np.diff(a) >= quiet_s]) - 1
    size = np.bincount(bid)
    sig = size[bid] >= min_lines
    starts = np.r_[0, np.flatnonzero(np.diff(bid)) + 1]
    ends = np.r_[starts[1:] - 1, a.size - 1]
    table = [{"start": int(a[s]), "end": int(a[e]), "lines": int(size[k]), "significant": bool(size[k] >= min_lines)}
             for k, (s, e) in enumerate(zip(starts, ends))]
    return bid, sig, table


def _cs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)


def _win(cs: np.ndarray, end: np.ndarray, length: int) -> np.ndarray:
    """Sum over bins (end - length, end] for each end index, clipped at 0."""
    lo = np.clip(end - length + 1, 0, None)
    return cs[end + 1] - cs[lo]


def _entropy_rows(m) -> np.ndarray:
    """Shannon entropy of each row of a non-negative CSR matrix."""
    m = m.tocsr()
    tot = np.asarray(m.sum(1)).ravel()
    out = np.zeros(m.shape[0])
    for i in np.flatnonzero(tot > 0):
        d = m.data[m.indptr[i]:m.indptr[i + 1]] / tot[i]
        out[i] = -(d * np.log(d)).sum()
    return out


def _shift_sum(m, k: int):
    """Sparse sum of rows (i-k+1 .. i) for every i (rolling window over bins)."""
    import scipy.sparse as sp
    m = m.tocsr()
    acc = m.copy()
    for s in range(1, k):
        shifted = sp.vstack([sp.csr_matrix((s, m.shape[1])), m[:-s]]).tocsr()
        acc = acc + shifted
    return acc.tocsr()


def _cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=1)
    nbn = np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nbn > 0)
    out = np.zeros(len(a))
    out[ok] = 1 - (a[ok] * b[ok]).sum(1) / (na[ok] * nbn[ok])
    return out


def build(system: str, drop_frac: float = 0.0, seed: int = 0) -> dict:
    """Build samples for `system`. drop_frac > 0 hides that share of templates during the training period only
    (L3 "unseen templates" test); outputs are then written under the name <system>_drop<pct>s<seed>."""
    out = system if drop_frac == 0 else f"{system}_drop{int(round(drop_frac * 100))}s{seed}"
    import polars as pl
    import scipy.sparse as sp

    tpl = pl.read_parquet(C.TEMPLATES / f"{system}.parquet")
    E = np.load(C.TEMPLATES / f"{system}_emb.npy")
    stats = pl.read_parquet(C.BINS / f"{system}_stats.parquet")
    tb = pl.read_parquet(C.BINS / f"{system}_tpl.parquet")
    alert_df = pl.read_parquet(C.BINS / f"{system}_alerts.parquet").sort(["ts", "line_no"])
    alerts = alert_df["ts"].to_numpy()
    _, sig_mask, inc_table = incidents(alerts)
    sig_alerts = alerts[sig_mask]

    b0 = int(stats["bin"].min())
    nb = int(stats["bin"].max()) - b0 + 1
    T = tpl.height
    row_of = dict(zip(tpl["tpl"].to_list(), range(T)))
    cat_idx = np.array([CATS.index(c) for c in tpl["category"].to_list()])
    sev = tpl["lexsev"].to_numpy().astype(int)

    bi = (tb["bin"].to_numpy() - b0).astype(np.int64)
    ti = np.array([row_of[t] for t in tb["tpl"].to_list()], dtype=np.int64)
    cnt = tb["n"].to_numpy().astype(np.float64)
    if drop_frac > 0:
        lo_, hi_ = DAY + 6 * HOUR, nb - 1 - max(HORIZONS) // 5
        a1_ = lo_ + int(SPLIT[0] * (hi_ - lo_))
        hidden = np.random.default_rng(seed).random(T) < drop_frac
        keep_rows = ~((bi < a1_) & hidden[ti])
        bi, ti, cnt = bi[keep_rows], ti[keep_rows], cnt[keep_rows]
        C.log(f"{system}: hiding {hidden.sum()} templates ({drop_frac:.0%}) in the training period")
    M = sp.csr_matrix((cnt, (bi, ti)), shape=(nb, T))

    def dense(col):
        out = np.zeros(nb)
        out[stats["bin"].to_numpy() - b0] = stats[col].to_numpy()
        return out

    n, nodes, err_nodes, top, al_any = (dense(c) for c in ("n", "nodes", "err_nodes", "top_node_n", "alerts"))
    al = np.bincount(sig_alerts // C.BIN_S - b0, minlength=nb).astype(float)[:nb]   # significant-incident alerts
    catc = np.zeros((nb, len(CATS)))
    np.add.at(catc, (bi, cat_idx[ti]), cnt)
    catn = np.zeros((nb, len(CATS)))                      # distinct nodes emitting each category per bin
    cn_path = C.BINS / f"{system}_catnodes.parquet"
    if cn_path.exists():
        cn = pl.read_parquet(cn_path)
        cb = (cn["bin"].to_numpy() - b0).astype(np.int64)
        ok = (cb >= 0) & (cb < nb)
        ck = np.array([CATS.index(c) for c in cn["category"].to_list()])
        np.add.at(catn, (cb[ok], ck[ok]), cn["nodes"].to_numpy()[ok].astype(float))
    sevc = np.zeros((nb, 4))
    np.add.at(sevc, (bi, sev[ti]), cnt)
    first = np.full(T, nb, dtype=np.int64)
    np.minimum.at(first, ti, bi)
    novel = np.bincount(first[first < nb], minlength=nb).astype(float)
    emb = (M @ E).astype(np.float32)                       # nb x 384 count-weighted sums
    errmask = sev >= 2
    emb_err = (M[:, errmask] @ E[errmask]).astype(np.float32)
    C.log(f"{system}: {nb:,} bins, {T:,} templates, base arrays ready")

    # ---- series used by the universal stream
    series = {"total": n, "sev1": sevc[:, 1], "sev2": sevc[:, 2], "sev3": sevc[:, 3]}
    for k, c in enumerate(CATS):
        series[f"cat_{c}"] = catc[:, k]

    t_all = np.arange(nb)
    burn = DAY + 6 * HOUR
    maxh = max(HORIZONS) // 5
    cs_al = _cs(al)
    cs_n = _cs(n)
    recent_alerts = _win(cs_al, t_all, QUIET)
    h1_total = _win(cs_n, t_all, HOUR)
    elig = (t_all >= burn) & (t_all <= nb - 1 - maxh) & (recent_alerts == 0) & (h1_total > 0)
    t = t_all[elig]
    e = (t + b0 + 1) * C.BIN_S
    C.log(f"{system}: {t.size:,} eligible samples")

    feats: dict[str, np.ndarray] = {}
    h1_tot = _win(cs_n, t, HOUR)
    for name, x in series.items():
        cs = _cs(x)
        h1 = _win(cs, t, HOUR)
        m15 = _win(cs, t, Q)
        prev45 = h1 - m15
        base = _win(cs, t - HOUR, DAY) / 24.0                 # per-hour average over the 24 h before the window
        feats[f"lr_{name}"] = np.log1p(h1) - np.log1p(base)
        feats[f"gr_{name}"] = np.log1p(4 * m15) - np.log1p(prev45 * 4 / 3)
        h6 = _win(cs, t, 6 * HOUR) / 6.0
        base6 = _win(cs, t - 6 * HOUR, DAY) / 24.0
        feats[f"lr6_{name}"] = np.log1p(h6) - np.log1p(base6)
        if name != "total":
            feats[f"sh_{name}"] = h1 / (h1_tot + 1)
    cs_cn = _cs(catn)
    cn_h1 = _win(cs_cn, t, HOUR) / HOUR
    cn_m15 = _win(cs_cn, t, Q) / Q
    cn_prev = (_win(cs_cn, t, HOUR) - _win(cs_cn, t, Q)) / (HOUR - Q)
    cn_base = _win(cs_cn, t - HOUR, DAY) / DAY
    for k, c in enumerate(CATS):       # "how many nodes talk about c, vs usual" (one rebooting node counts as 1)
        feats[f"nlr_{c}"] = np.log1p(cn_h1[:, k]) - np.log1p(cn_base[:, k])
        feats[f"ngr_{c}"] = np.log1p(cn_m15[:, k]) - np.log1p(cn_prev[:, k])
    cs_nodes, cs_err, cs_top, cs_act = _cs(nodes), _cs(err_nodes), _cs(top), _cs(n > 0)
    feats["lr_nodes"] = np.log1p(_win(cs_nodes, t, HOUR) / HOUR) - np.log1p(_win(cs_nodes, t - HOUR, DAY) / DAY)
    feats["lr_err_nodes"] = np.log1p(_win(cs_err, t, HOUR) / HOUR) - np.log1p(_win(cs_err, t - HOUR, DAY) / DAY)
    feats["err_node_frac"] = _win(cs_err, t, HOUR) / (_win(cs_nodes, t, HOUR) + 1)
    feats["top_node_share"] = _win(cs_top, t, HOUR) / (h1_tot + 1)
    feats["active_frac"] = _win(cs_act, t, HOUR) / HOUR
    cs_nov = _cs(novel)
    feats["novel_h1"] = np.log1p(_win(cs_nov, t, HOUR))
    feats["novel_24h"] = np.log1p(_win(cs_nov, t, DAY))
    ch1 = _win(_cs(catc), t, HOUR)
    p = ch1 / np.maximum(ch1.sum(1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["cat_entropy"] = -np.nansum(np.where(p > 0, p * np.log(p), 0), 1) / np.log(len(CATS))
    W1 = _shift_sum(M, HOUR)
    W3 = _shift_sum(M, Q)
    feats["tpl_entropy"] = _entropy_rows(W1[t])
    feats["tpl_distinct"] = np.log1p(np.diff(W1[t].indptr))

    # ---- semantic stream
    cs_e, cs_r = _cs(emb), _cs(emb_err)
    e_h1, e_m15 = _win(cs_e, t, HOUR), _win(cs_e, t, Q)
    e_base = _win(cs_e, t - HOUR, DAY)
    r_h1, r_base = _win(cs_r, t, HOUR), _win(cs_r, t - HOUR, DAY)
    feats["sem_drift_1h"] = _cos_dist(e_h1, e_base)
    feats["sem_drift_15m"] = _cos_dist(e_m15, e_h1 - e_m15)
    feats["sem_err_drift"] = _cos_dist(r_h1, r_base)

    def unit(v):
        nv = np.linalg.norm(v, axis=1, keepdims=True)
        return np.where(nv > 0, v / np.maximum(nv, 1e-12), 0).astype(np.float16)

    # ---- splits (by time) and targets
    lo, hi = burn, nb - 1 - maxh
    span = hi - lo
    a1, a2 = lo + int(SPLIT[0] * span), lo + int(SPLIT[1] * span)
    split = np.full(t.size, "", dtype=object)
    split[t < a1] = "train"
    split[(t >= a1 + GAP) & (t < a2)] = "val"
    split[t >= a2 + GAP] = "test"
    keep = split != ""
    ons = np.array([r["start"] for r in inc_table if r["significant"]], dtype=np.int64)
    for H in HORIZONS:
        feats[f"y{H}"] = (_win(cs_al, t + H // 5, H // 5) > 0).astype(np.int8)

    # ---- baselines' inputs (use past labels; never model features)
    last_alert = np.full(nb, -1e18)
    al_bins = np.flatnonzero(al_any > 0)
    idx = np.searchsorted(al_bins, t, side="right") - 1
    mins_since = np.where(idx >= 0, (t - al_bins[np.clip(idx, 0, None)]) * 5.0, 1e6)
    feats["base_mins_since_alert"] = mins_since
    feats["base_alerts_prev_hour"] = _win(_cs(al_any), t, HOUR)

    # ---- system-specific stream: top templates by training-period volume
    train_rows = M[lo:a1]
    vol = np.asarray(train_rows.sum(0)).ravel()
    top_k = np.argsort(-vol)[:K_SPECIFIC]
    top_k = top_k[vol[top_k] > 0]
    tids = tpl["tpl"].to_numpy()
    W1t = W1[t][:, top_k].toarray()
    W3t = W3[t][:, top_k].toarray()
    for j, col in enumerate(top_k):
        feats[f"p1_{tids[col]}"] = np.log1p(W1t[:, j])
        feats[f"p15_{tids[col]}"] = np.log1p(W3t[:, j])

    df = pl.DataFrame({"bin": t + b0, "e": e, "split": split.astype(str), **{k: v for k, v in feats.items()}})
    df = df.filter(pl.Series(keep))
    df.write_parquet(C.FEATURES / f"{out}_samples.parquet")
    np.savez_compressed(C.FEATURES / f"{out}_semvec.npz", emb_h1=unit(e_h1)[keep], err_h1=unit(r_h1)[keep])
    np.save(C.FEATURES / f"{out}_onsets.npy", ons)
    pl.DataFrame(inc_table).write_parquet(C.FEATURES / f"{out}_incidents.parquet")

    # ---- per-bin sequences for neural models (causal 24 h baselines, per bin)
    stat_cols = []
    names = []
    for name, x in series.items():
        cs = _cs(x)
        base = _win(cs, t_all - 1, DAY) / DAY
        stat_cols.append(np.log1p(x) - np.log1p(base))
        names.append(f"lr_{name}")
        if name != "total":
            stat_cols.append(x / (n + 1))
            names.append(f"sh_{name}")
    cn_base_bin = _win(cs_cn, t_all - 1, DAY) / DAY
    for k, c in enumerate(CATS):
        stat_cols.append(np.log1p(catn[:, k]) - np.log1p(cn_base_bin[:, k]))
        names.append(f"nlr_{c}")
    stat_cols += [np.log1p(nodes) - np.log1p(_win(cs_nodes, t_all - 1, DAY) / DAY), err_nodes / (nodes + 1),
                  top / (n + 1), np.log1p(novel), (n > 0).astype(float)]
    names += ["lr_nodes", "err_node_frac", "top_node_share", "novel", "active"]
    stat = np.stack(stat_cols, 1).astype(np.float32)
    np.savez_compressed(C.FEATURES / f"{out}_perbin.npz", stat=stat, stat_names=np.array(names),
                        sem=unit(emb), err=unit(emb_err), b0=b0)

    info = {"system": out, "drop_frac": drop_frac, "bins": nb, "templates": T, "samples": int(df.height),
            "per_split": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
            "positives_y30": {s: int(df.filter(pl.col("split") == s)["y30"].sum()) for s in ("train", "val", "test")},
            "positives_y60": {s: int(df.filter(pl.col("split") == s)["y60"].sum()) for s in ("train", "val", "test")},
            "onsets_total": int(ons.size), "alert_bursts": len(inc_table), "min_lines": MIN_LINES,
            "onsets_per_split": {s: int(((ons >= (lo_ + b0) * C.BIN_S) & (ons < (hi_ + b0) * C.BIN_S)).sum())
                                 for s, (lo_, hi_) in {"train": (lo, a1), "val": (a1 + GAP, a2),
                                                       "test": (a2 + GAP, hi + maxh)}.items()},
            "split_bins": {"train": [lo + b0, a1 + b0], "val": [a1 + GAP + b0, a2 + b0], "test": [a2 + GAP + b0, hi + b0]},
            "n_features": {"U": sum(1 for k in feats if not k.startswith(("p1_", "p15_", "y", "base_", "sem_"))),
                           "S_drift": 3, "S_vectors": 768, "P": 2 * len(top_k)}}
    C.write_json(C.REPORTS / f"features_{out}.json", info)
    C.log(f"features {info}")
    return info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=list(C.SYSTEMS))
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for s in a.systems:
        build(s, a.drop, a.seed)
