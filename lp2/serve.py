"""Deployable predictors: train once, then answer "what is the risk at time t, why, and what should I do?"

    python -m lp2.serve train                      # fit final models for bgl + thunderbird (+ BGL->TB transfer)
    python -m lp2.serve risk bgl --at 1129000000   # JSON answer for one moment (nearest sample at or before t)

Final models: LightGBM M5s (universal + semantic, transferable) and M6 (+ system-specific), per horizon
30/60/120/360 min, trained on the train split with early stopping on validation; Platt calibration and alarm
thresholds per false-alarm budget fitted on validation. Risk tier:
    High    probability above the 0.5-false-alarms-per-day threshold
    Medium  above the 2-per-day threshold
    Low     otherwise
`transfer_bgl_to_thunderbird` is the BGL-trained M5s with label-free (Z1) thresholds from unlabelled
Thunderbird logs: the setup for a system the model has never seen.
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

from . import common as C
from . import metrics as Mx
from .data import SemPCA, SysData, matrix
from .models import LEARNED, fit
from .playbook import ACTIONS, category_of_feature, describe_feature

HORIZONS = (30, 60, 120, 360)
TIER_BUDGETS = {"High": 0.5, "Medium": 2.0}
FINAL_MODELS = ("M5s_lgbm_US", "M6_lgbm_USP")


def _path(name: str):
    return C.MODELS / f"final_{name}.pkl"


def train_one(system: str, model: str, H: int, target: str | None = None) -> dict:
    from sklearn.linear_model import LogisticRegression
    d = SysData.load(system)
    tr, va = d.idx("train"), d.idx("val")
    pca = SemPCA(d, tr)
    kind, fs = LEARNED[model]
    (Xtr, names), (Xva, _) = matrix(d, fs, tr, pca), matrix(d, fs, va, pca)
    m = fit(kind, Xtr, d.y(H, tr), Xva, d.y(H, va), names)
    sv = m.predict(Xva)
    # Platt scaling on the logit of the raw score: smoother than isotonic, never claims 0 or 100%
    iso = LogisticRegression(C=1.0).fit(_logit(sv)[:, None], d.y(H, va))
    e_va, y_va, ons, days = d.e(va), d.y(H, va), d.onsets_in("val"), d.days("val")
    thr = {b: Mx.threshold_for_budget(e_va, y_va, sv, ons, H * 60, days, b) for b in (0.5, 1.0, 2.0, 5.0)}
    p_cols = d.p_cols
    if target:   # label-free thresholds on the unlabelled target validation period
        T = SysData.load(target)
        Xt, _ = matrix(T, fs, T.idx("val"), pca)
        st = m.predict(Xt)
        thr = {b: Mx.threshold_label_free(T.e(T.idx("val")), st, T.days("val"), b) for b in (0.5, 1.0, 2.0, 5.0)}
    obj = {"system": system, "target": target, "model": model, "H": H, "fs": fs, "names": names, "pca": pca,
           "p_cols": p_cols, "est": m, "iso": iso, "thr": thr}
    tag = f"transfer_{system}_to_{target}_{model}_H{H}" if target else f"{system}_{model}_H{H}"
    with open(_path(tag), "wb") as f:
        pickle.dump(obj, f)
    C.log(f"final {tag}: thresholds {thr}")
    return obj


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrated(obj: dict, raw) -> np.ndarray:
    return obj["iso"].predict_proba(_logit(np.atleast_1d(raw))[:, None])[:, 1]


def train_all():
    for s in ("bgl", "thunderbird"):
        for model in FINAL_MODELS:
            for H in HORIZONS:
                train_one(s, model, H)
    for H in HORIZONS:
        train_one("bgl", "M5s_lgbm_US", H, target="thunderbird")


def load(tag: str) -> dict:
    with open(_path(tag), "rb") as f:
        return pickle.load(f)


def _evidence(system: str, e: int, top: int = 5) -> list[dict]:
    """Message types most above their usual rate in the hour before e, with one raw line number each."""
    import polars as pl
    b = e // C.BIN_S - 1
    tb = pl.read_parquet(C.BINS / f"{system}_tpl.parquet").filter((pl.col("bin") > b - 300) & (pl.col("bin") <= b))
    hour = tb.filter(pl.col("bin") > b - 12).group_by("tpl").agg(pl.col("n").sum().alias("hour"))
    base = tb.filter(pl.col("bin") <= b - 12).group_by("tpl").agg((pl.col("n").sum() / 24).alias("usual_per_hour"))
    tp = pl.read_parquet(C.TEMPLATES / f"{system}.parquet").select("tpl", "template", "category", "lexsev", "first_line")
    # score = how far above usual (log ratio) x how serious the words are; at least 3 lines in the hour
    t = (hour.join(base, on="tpl", how="left").fill_null(0).filter(pl.col("hour") >= 3)
         .with_columns(((pl.col("hour") + 1) / (pl.col("usual_per_hour") + 1)).alias("ratio"))
         .join(tp, on="tpl", how="left")
         .with_columns((pl.col("ratio").log() * (1 + pl.col("lexsev").cast(pl.Float64))).alias("score"))
         .filter(pl.col("ratio") >= 2).sort("score", descending=True).head(top))
    return [{"template": r["template"], "category": r["category"], "last_hour": int(r["hour"]),
             "usual_per_hour": round(float(r["usual_per_hour"]), 1), "ratio": round(float(r["ratio"]), 1),
             "severity": int(r["lexsev"]), "example_line_no": int(r["first_line"])} for r in t.iter_rows(named=True)]


def _readable_drivers(names, contrib, x, top: int = 5) -> list[dict]:
    """Shapley contributions turned into operator-readable reasons.

    All semantic PCA components are summed into one "message content" driver (single components have no
    meaning on their own); ratio features whose value is within 1.5x of usual are skipped (they pushed the score
    only relative to the model's average, which is not a useful reason)."""
    import math
    rows, sem = [], 0.0
    for k, n in enumerate(names):
        c = float(contrib[k])
        if n.startswith(("sem_pc", "err_pc")):
            sem += c
            continue
        if c <= 0:
            continue
        if n.startswith(("lr_", "lr6_", "gr_", "nlr_", "ngr_")) and abs(x[k]) < math.log(1.5):
            continue
        rows.append({"feature": n, "contribution": round(c, 3), "meaning": describe_feature(n, float(x[k]))})
    if sem > 0:
        rows.append({"feature": "semantic_stream", "contribution": round(sem, 3),
                     "meaning": "the kind of messages in the last hour (their meaning, from the MiniLM embeddings) "
                                "resembles the hours before past incidents"})
    return sorted(rows, key=lambda r: -r["contribution"])[:top]


def risk(system: str, at: int, horizon: int = 120, model: str = "M5s_lgbm_US", tag: str | None = None) -> dict:
    tag = tag or f"{system}_{model}_H{horizon}"
    obj = load(tag)
    d = SysData.load(system)
    e_all = d.col("e")
    i = int(np.searchsorted(e_all, at, side="right") - 1)
    if i < 0:
        return {"error": "no sample before this time"}
    idx = np.array([i])
    X, names = matrix(d, obj["fs"], idx, obj["pca"], obj["p_cols"])
    raw = float(obj["est"].predict(X)[0])
    prob = float(calibrated(obj, raw)[0])
    tier = "High" if raw >= obj["thr"][TIER_BUDGETS["High"]] else ("Medium" if raw >= obj["thr"][TIER_BUDGETS["Medium"]] else "Low")
    contrib = np.mean([e.booster_.predict(X, pred_contrib=True)[0][:-1] for e in obj["est"].ests], axis=0)
    drivers_raw = [{"feature": names[k], "contribution": round(float(contrib[k]), 3),
                    "value": round(float(X[0, k]), 3)} for k in np.argsort(-contrib)[:10] if contrib[k] > 0]
    drivers = _readable_drivers(names, contrib, X[0])
    evidence = _evidence(system, int(e_all[i]))
    cats = [ev["category"] for ev in evidence]
    cats += [c for c in (category_of_feature(dv["feature"]) for dv in drivers) if c]
    seen, recs = set(), []
    for c in cats:
        if c in ACTIONS and c not in seen:
            seen.add(c)
            recs.append({"category": c, "action": ACTIONS[c][0], "checks": ACTIONS[c][1]})
    return {"system": system, "at": int(e_all[i]), "horizon_min": horizon, "model": tag,
            "probability": round(prob, 3), "raw_score": round(raw, 4), "tier": tier,
            "drivers": drivers, "drivers_raw": drivers_raw, "evidence": evidence,
            "evidence_note": ("message types at >= 2x their usual rate in the last hour (>= 3 lines)" if evidence else
                              "nothing in the last hour is at >= 2x its usual rate"),
            "recommendations": recs[:3],
            "note": "probability calibrated on validation data; tiers from false-alarm budgets (High 0.5/day, Medium 2/day)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "risk"])
    ap.add_argument("system", nargs="?")
    ap.add_argument("--at", type=int)
    ap.add_argument("--horizon", type=int, default=120)
    a = ap.parse_args()
    if a.cmd == "train":
        train_all()
    else:
        print(json.dumps(risk(a.system, a.at, a.horizon), indent=2))
