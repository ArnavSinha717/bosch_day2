"""Incident-prediction metrics, scored per incident (onset) and per alarm episode, not per sample.

Definitions (H = horizon in seconds; samples are the eligible 5-minute bin ends `e`):
    alarm            a sample whose score >= threshold
    alarm episode    consecutive alarms with gaps <= 30 min merge into one episode (one page to the operator)
    true episode     an episode containing at least one alarm with an onset in (e, e + H]
    false alarm      an episode with no such alarm; reported per day of test data
    onset detected   some alarm at e with o - H <= e < o; lead time = o - earliest such e
    predictable      some eligible sample exists in [o - H, o) (onsets after a long silent gap are not)

No point-adjust: a detection only counts if the alarm came before the onset (Kim et al., AAAI 2022).
Thresholds are chosen on validation for a false-alarm budget and then frozen for test.
"""
from __future__ import annotations

import numpy as np

MERGE_S = 1800


def episodes(e: np.ndarray, alarm: np.ndarray, merge_s: int = MERGE_S) -> list[np.ndarray]:
    idx = np.flatnonzero(alarm)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(e[idx]) > merge_s) + 1
    return np.split(idx, cuts)


def onset_hits(e: np.ndarray, alarm: np.ndarray, ons: np.ndarray, H: int):
    """For each onset: detected (bool), lead seconds (nan if missed), predictable (bool)."""
    ae = e[alarm]
    det = np.zeros(ons.size, bool)
    lead = np.full(ons.size, np.nan)
    pred = np.zeros(ons.size, bool)
    for i, o in enumerate(ons):
        lo, hi = np.searchsorted(e, o - H, "left"), np.searchsorted(e, o, "left")
        pred[i] = hi > lo
        a_lo, a_hi = np.searchsorted(ae, o - H, "left"), np.searchsorted(ae, o, "left")
        if a_hi > a_lo:
            det[i] = True
            lead[i] = o - ae[a_lo]
    return det, lead, pred


def at_threshold(e, y, scores, thr, ons, H, days) -> dict:
    out = at_alarm(e, y, scores >= thr, ons, H, days)
    out["threshold"] = float(thr)
    return out


def at_alarm(e, y, alarm, ons, H, days) -> dict:
    """Metrics for a given boolean alarm vector (thresholds may differ per time block)."""
    eps = episodes(e, alarm)
    true_eps = sum(1 for ep in eps if y[ep].any())
    fa = len(eps) - true_eps
    det, lead, pred = onset_hits(e, alarm, ons, H)
    n = ons.size
    return {
        "onsets": int(n),
        "predictable_onsets": int(pred.sum()),
        "detected": int(det.sum()),
        "recall": float(det.mean()) if n else None,
        "recall_predictable": float(det[pred].mean()) if pred.any() else None,
        "episodes": len(eps),
        "false_alarms": int(fa),
        "false_alarms_per_day": fa / days if days else None,
        "episode_precision": true_eps / len(eps) if eps else None,
        "median_lead_min": float(np.nanmedian(lead) / 60) if det.any() else None,
        "mean_lead_min": float(np.nanmean(lead) / 60) if det.any() else None,
    }


def threshold_for_budget(e, y, scores, ons, H, days, budget: float) -> float:
    """Lowest threshold whose false alarms per day on this (validation) data stay within budget."""
    qs = np.unique(np.quantile(scores, np.linspace(0.5, 1.0, 301)))
    best = float(qs[-1]) + 1e-9
    for thr in qs[::-1]:
        alarm = scores >= thr
        eps = episodes(e, alarm)
        fa = sum(1 for ep in eps if not y[ep].any())
        if fa / days <= budget:
            best = float(thr)
        else:
            break
    return best


def threshold_label_free(e, scores, days, budget: float) -> float:
    """Threshold giving at most `budget` alarm episodes per day on unlabelled data (no labels used)."""
    qs = np.unique(np.quantile(scores, np.linspace(0.5, 1.0, 301)))
    best = float(qs[-1]) + 1e-9
    for thr in qs[::-1]:
        if len(episodes(e, scores >= thr)) / days <= budget:
            best = float(thr)
        else:
            break
    return best


def ranking(y, scores) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    if y.min() == y.max():
        return {"ap": None, "roc_auc": None, "base_rate": float(y.mean())}
    return {"ap": float(average_precision_score(y, scores)), "roc_auc": float(roc_auc_score(y, scores)),
            "base_rate": float(y.mean())}


def calibration(y, p, bins: int = 10) -> dict:
    p = np.clip(p, 0, 1)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"brier": brier, "ece": float(ece)}


def bootstrap(e, y, scores, thr, ons, H, day0, n_days, reps: int = 500, seed: int = 0, other=None,
              alarm=None) -> dict:
    """Block bootstrap over days: 95% CI for recall, false alarms/day and AP.

    `other` = (scores_b, thr_b) gives a paired CI for the difference (this model - other) on the same resamples.
    """
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    sday = ((e - day0) // 86400).astype(int)
    oday = ((ons - day0) // 86400).astype(int)

    def per_day(sc, th, al=None):
        al = (sc >= th) if al is None else al
        det, _, _ = onset_hits(e, al, ons, H)
        fa_day = np.zeros(n_days)
        for ep in episodes(e, al):
            if not y[ep].any():
                d = sday[ep[0]]
                if 0 <= d < n_days:
                    fa_day[d] += 1
        return det, fa_day

    detA, faA = per_day(scores, thr, alarm)
    if other is not None:
        detB, faB = per_day(*other)
    by_day_s = [np.flatnonzero(sday == d) for d in range(n_days)]
    by_day_o = [np.flatnonzero(oday == d) for d in range(n_days)]
    out = {"recall": [], "fa_per_day": [], "ap": [], "d_recall": [], "d_ap": []}
    for _ in range(reps):
        days = rng.integers(0, n_days, n_days)
        si = np.concatenate([by_day_s[d] for d in days])
        oi = np.concatenate([by_day_o[d] for d in days])
        if oi.size == 0 or si.size == 0 or y[si].min() == y[si].max():
            continue
        rA = detA[oi].mean()
        out["recall"].append(rA)
        out["fa_per_day"].append(faA[days].sum() / n_days)
        apA = average_precision_score(y[si], scores[si])
        out["ap"].append(apA)
        if other is not None:
            out["d_recall"].append(rA - detB[oi].mean())
            out["d_ap"].append(apA - average_precision_score(y[si], other[0][si]))
    res = {}
    for k, v in out.items():
        if v:
            res[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return res
