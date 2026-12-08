"""Label-free anomaly detection per 5-minute bin ("is something unusual happening right now?").

    python -m lp2.detect

Unlike the predictor, this answers a *detection* question and uses no labels to train. Every active bin is
described by the per-bin universal statistics (60 numbers: per-category / per-severity log ratio to the trailing
24 h, node spread, novelty) and optionally its mean embedding (all lines and error lines, PCA to 16 + 16).
Detectors are fitted on the training period only; scores on the test period are checked against the admins'
alert labels (bin contains >= 1 alert line), which are used for scoring only.

    D0_error_ratio     per-bin log ratio of error-like lines to their 24 h mean        (rule)
    D1_novelty         log(1 + never-seen templates in the bin)                         (rule)
    D2_iforest_stat    Isolation Forest on the 60 statistics
    D3_iforest_sem     Isolation Forest on statistics + semantic PCA
    D4_knn_sem         distance to the 10 nearest training bins in semantic space only
    D5 / D6            Isolation Forest / kNN on statistics + semantics, fitted only on training bins with no alert
                       (semi-supervised: labels select the training data, never the inputs)
Writes day2/reports/detect_<system>.json and per-bin test scores to data/day2/models/detect_<system>.npz.
"""
from __future__ import annotations

import json

import numpy as np

from . import common as C


def run(system: str) -> dict:
    import polars as pl
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neighbors import NearestNeighbors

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
    burn = 288
    tr = np.flatnonzero(active & (t >= burn) & (t < tr_end))
    te = np.flatnonzero(active & (t >= te_start))
    X = np.nan_to_num(stat, nan=0.0, posinf=10, neginf=-10)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd
    pe = PCA(16, random_state=0).fit(sem[tr])
    pr = PCA(16, random_state=0).fit(err[tr])
    S = np.hstack([pe.transform(sem), pr.transform(err)])
    y = (alerts[te] > 0).astype(int)

    scores = {
        "D0_error_ratio": X[te, names.index("lr_sev2")] + X[te, names.index("lr_sev3")],
        "D1_novelty": X[te, names.index("novel")],
    }
    f2 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(Xs[tr])
    scores["D2_iforest_stat"] = -f2.score_samples(Xs[te])
    XS = np.hstack([Xs, S / (S[tr].std(0) + 1e-6)])
    f3 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(XS[tr])
    scores["D3_iforest_sem"] = -f3.score_samples(XS[te])
    # semi-supervised variants: same detectors, fitted only on training bins WITHOUT alert lines (labels choose the
    # training data, never the inputs). Needed when failures are common enough to look "normal" (Thunderbird VAPI).
    trn = tr[alerts[tr] == 0]
    f5 = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(XS[trn])
    scores["D5_iforest_sem_normal_only"] = -f5.score_samples(XS[te])
    subn = trn if trn.size <= 20000 else np.random.default_rng(0).choice(trn, 20000, replace=False)
    nn5 = NearestNeighbors(n_neighbors=10).fit(XS[subn])
    scores["D6_knn_stat_sem_normal_only"] = nn5.kneighbors(XS[te])[0].mean(1)
    sub = tr if tr.size <= 20000 else np.random.default_rng(0).choice(tr, 20000, replace=False)
    nn = NearestNeighbors(n_neighbors=10).fit(S[sub])
    scores["D4_knn_sem"] = nn.kneighbors(S[te])[0].mean(1)

    res = {"system": system, "train_bins": int(tr.size), "test_bins": int(te.size), "test_alert_bins": int(y.sum()),
           "base_rate": float(y.mean()), "detectors": {}}
    for k, s in scores.items():
        s = np.nan_to_num(s)
        top = np.argsort(-s)[: max(1, int(0.05 * s.size))]
        res["detectors"][k] = {"roc_auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)),
                               "precision_top5pct": float(y[top].mean()),
                               "recall_top5pct": float(y[top].sum() / max(y.sum(), 1))}
        C.log(f"detect {system} {k}: AUC {res['detectors'][k]['roc_auc']:.3f} AP {res['detectors'][k]['ap']:.3f} "
              f"(base {res['base_rate']:.3f})")
    np.savez_compressed(C.MODELS / f"detect_{system}.npz", bin=te + b0, y=y, **scores)
    C.write_json(C.REPORTS / f"detect_{system}.json", res)
    return res


if __name__ == "__main__":
    for s in C.SYSTEMS:
        run(s)
