"""Run prediction experiments and write day2/reports/pred_<name>.json.

    python -m lp2.experiments indomain bgl            # L1: unseen future time, same system
    python -m lp2.experiments cross bgl thunderbird   # L4: train on one system, test on another

Protocol (identical for every model)
  * train split fits the model; val split picks early stopping, the isotonic calibrator and the thresholds;
    test split is touched once, for the numbers in the report.
  * thresholds are set for a false-alarm budget per day (0.5, 1, 2, 5) on validation.
  * cross-system thresholds:
        Z0  source validation threshold used as-is (no target data at all)
        Z1  label-free: target validation period scored without labels, threshold set so alarm episodes/day
            stay within budget
        F-k k labelled target days (the last k days of target validation) recalibrate threshold + isotonic
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import common as C
from . import metrics as Mx
from .data import SemPCA, SysData, matrix
from .models import BASELINES, LEARNED, fit

BUDGETS = (0.5, 1.0, 2.0, 5.0)
PRIMARY_BUDGET = 1.0
HORIZONS_DEFAULT = (15, 30, 60, 120)


def pack(d: SysData, split: str, H: int, scores: np.ndarray, idx: np.ndarray) -> dict:
    return {"e": d.e(idx), "y": d.y(H, idx), "s": scores, "ons": d.onsets_in(split), "days": d.days(split),
            "day0": d.window(split)[0]}


def evaluate(val: dict, test: dict, H_s: int, thr_override: dict | None = None) -> dict:
    """Thresholds from val (or override), metrics on test."""
    from sklearn.isotonic import IsotonicRegression
    out = {"ranking": Mx.ranking(test["y"], test["s"]), "at_budget": {}}
    for b in BUDGETS:
        thr = (thr_override or {}).get(b)
        if thr is None:
            thr = Mx.threshold_for_budget(val["e"], val["y"], val["s"], val["ons"], H_s, val["days"], b)
        out["at_budget"][str(b)] = Mx.at_threshold(test["e"], test["y"], test["s"], thr, test["ons"], H_s, test["days"])
    if val["y"].min() != val["y"].max():
        iso = IsotonicRegression(out_of_bounds="clip").fit(val["s"], val["y"])
        out["calibration"] = Mx.calibration(test["y"], iso.predict(test["s"]))
    return out


def _boot(test, H_s, s, thr, ref=None):
    n_days = int(np.ceil(test["days"]))
    return Mx.bootstrap(test["e"], test["y"], s, thr, test["ons"], H_s, test["day0"], n_days, reps=500, other=ref)


def run_indomain(system: str, horizons=HORIZONS_DEFAULT, models=None) -> dict:
    d = SysData.load(system)
    tr, va, te = d.idx("train"), d.idx("val"), d.idx("test")
    pca = SemPCA(d, tr)
    res = {"experiment": "indomain", "system": system, "train_days": d.days("train"), "val_days": d.days("val"),
           "test_days": d.days("test"), "onsets": {s: int(d.onsets_in(s).size) for s in ("train", "val", "test")},
           "horizons": {}}
    mats = {}
    for fs in {fs for _, fs in LEARNED.values()}:
        mats[fs] = [matrix(d, fs, ix, pca) for ix in (tr, va, te)]
    for H in horizons:
        H_s = H * 60
        ytr, yva = d.y(H, tr), d.y(H, va)
        R, scores, thrs, extra = {}, {}, {}, {}
        for name, fn in BASELINES.items():
            scores[name] = (fn(d, va), fn(d, te))
        for name, (kind, fs) in LEARNED.items():
            if models and name not in models:
                continue
            (Xtr, names), (Xva, _), (Xte, _) = mats[fs]
            t0 = time.time()
            m = fit(kind, Xtr, ytr, Xva, yva, names)
            scores[name] = (m.predict(Xva), m.predict(Xte))
            extra[name] = {"top_features": m.importance(), "best_iterations": m.best_iters,
                           "fit_seconds": round(time.time() - t0, 1), "n_features": len(names)}
            if m.kind == "lgbm":
                per_seed = [Mx.ranking(d.y(H, te), e.predict_proba(Xte)[:, 1])["ap"] for e in m.ests]
                extra[name]["test_ap_per_seed"] = per_seed
                if H == 30:
                    out = C.MODELS / f"indomain_{system}"
                    out.mkdir(parents=True, exist_ok=True)
                    for k, e in enumerate(m.ests):
                        e.booster_.save_model(str(out / f"{name}_H{H}_seed{k}.txt"))
        for name, (sv, st) in scores.items():
            val, test = pack(d, "val", H, sv, va), pack(d, "test", H, st, te)
            R[name] = evaluate(val, test, H_s)
            R[name].update(extra.get(name, {}))
            thrs[name] = R[name]["at_budget"][str(PRIMARY_BUDGET)]["threshold"]
        test0 = pack(d, "test", H, None, te)
        for name in scores:
            st = scores[name][1]
            ref = (scores["B0_persistence"][1], thrs["B0_persistence"])
            R[name]["bootstrap_vs_B0"] = _boot(test0, H_s, st, thrs[name], ref)
        if "M6_lgbm_USP" in scores and "M4_lgbm_P" in scores:
            R["M6_lgbm_USP"]["bootstrap_vs_M4"] = _boot(test0, H_s, scores["M6_lgbm_USP"][1], thrs["M6_lgbm_USP"],
                                                        (scores["M4_lgbm_P"][1], thrs["M4_lgbm_P"]))
        res["horizons"][str(H)] = R
        np.savez_compressed(C.MODELS / f"scores_indomain_{system}_H{H}.npz", e=d.e(te), y=d.y(H, te),
                            **{k: v[1] for k, v in scores.items()}, **{f"thr_{k}": v for k, v in thrs.items()})
        C.log(f"indomain {system} H={H}: " + ", ".join(
            f"{k} AP={v['ranking']['ap']:.3f} R@1={v['at_budget']['1.0']['recall']:.2f}" for k, v in R.items()))
    C.write_json(C.REPORTS / f"pred_indomain_{system}.json", res)
    return res


def _cross_neural(S: SysData, T: SysData, tr, va, tva, tte, seeds=(0, 1)):
    """Train each neural model on the source system once (all horizons); predict source val, target val/test.

    Target statistics are normalised with the *source* training mean/std: no target information is used."""
    from .neural import HZ, NEURAL, PerBin, train_predict
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ps, pt = PerBin(S.system, dev), PerBin(T.system, dev)
    tb = lambda d, pb, ix: (d.col("bin", ix) - pb.b0).astype(np.int64)  # noqa: E731
    Y = lambda d, ix: np.stack([d.y(h, ix) for h in HZ], 1).astype(np.float32)  # noqa: E731
    mu = ps.stat_raw[tb(S, ps, tr)].mean(0)
    sd = ps.stat_raw[tb(S, ps, tr)].std(0) + 1e-6
    ps.normalize(mu, sd)
    pt.normalize(mu, sd)
    out = {}
    for kind in NEURAL:
        runs = [train_predict(kind, ps, tb(S, ps, tr), Y(S, tr), tb(S, ps, va), Y(S, va),
                              [(pt, tb(T, pt, tva)), (pt, tb(T, pt, tte))], seed=s) for s in seeds]
        out[kind] = (list(HZ), np.mean([r[0] for r in runs], 0), np.mean([r[1][0] for r in runs], 0),
                     np.mean([r[1][1] for r in runs], 0))
        C.log(f"cross neural {S.system}->{T.system} {kind} trained")
    return out


def run_cross(src: str, tgt: str, horizons=HORIZONS_DEFAULT, ks=(1, 3, 7), neural: bool = True) -> dict:
    S, T = SysData.load(src), SysData.load(tgt)
    tr, va = S.idx("train"), S.idx("val")
    tva, tte = T.idx("val"), T.idx("test")
    pca = SemPCA(S, tr)
    res = {"experiment": "cross", "source": src, "target": tgt, "target_test_days": T.days("test"),
           "target_test_onsets": int(T.onsets_in("test").size), "horizons": {}}
    learned = {k: v for k, v in LEARNED.items() if "P" not in v[1]}
    neural_preds = _cross_neural(S, T, tr, va, tva, tte) if neural else {}
    for H in horizons:
        H_s = H * 60
        R = {}
        cand = {}
        for name, fn in BASELINES.items():
            cand[name] = (None, fn(T, tva), fn(T, tte))
        for name, (hz, pv, ptv, ptt) in neural_preds.items():
            if H in hz:
                k = hz.index(H)
                cand[name] = (pv[:, k], ptv[:, k], ptt[:, k])
        for name, (kind, fs) in learned.items():
            (Xtr, names), (Xva, _) = matrix(S, fs, tr, pca), matrix(S, fs, va, pca)
            m = fit(kind, Xtr, S.y(H, tr), Xva, S.y(H, va), names)
            Xtv, _ = matrix(T, fs, tva, pca)
            Xtt, _ = matrix(T, fs, tte, pca)
            cand[name] = (m.predict(Xva), m.predict(Xtv), m.predict(Xtt))
            if H == 30:
                out = C.MODELS / f"cross_{src}_to_{tgt}"
                out.mkdir(parents=True, exist_ok=True)
                if m.kind == "lgbm":
                    for k, e in enumerate(m.ests):
                        e.booster_.save_model(str(out / f"{name}_H{H}_seed{k}.txt"))
        test = lambda s: pack(T, "test", H, s, tte)  # noqa: E731
        for name, (s_src_val, s_tval, s_tte) in cand.items():
            r = {"ranking": Mx.ranking(T.y(H, tte), s_tte)}
            if s_src_val is not None:   # Z0: source validation thresholds
                r["Z0"] = evaluate(pack(S, "val", H, s_src_val, va), test(s_tte), H_s)["at_budget"]
            tv_e, tv_days = T.e(tva), T.days("val")
            z1 = {b: Mx.threshold_label_free(tv_e, s_tval, tv_days, b) for b in BUDGETS}
            r["Z1"] = evaluate(pack(T, "val", H, s_tval, tva), test(s_tte), H_s, thr_override=z1)["at_budget"]
            for k in ks:
                lo = T.window("val")[1] - k * 86400
                sel = tv_e >= lo
                ons_k = T.onsets_in("val")
                ons_k = ons_k[ons_k >= lo]
                vk = {"e": tv_e[sel], "y": T.y(H, tva)[sel], "s": s_tval[sel], "ons": ons_k, "days": float(k), "day0": lo}
                ev = evaluate(vk, test(s_tte), H_s)
                r[f"F{k}"] = ev["at_budget"]
                if "calibration" in ev:
                    r[f"F{k}_calibration"] = ev["calibration"]
            R[name] = r
        res["horizons"][str(H)] = R
        np.savez_compressed(C.MODELS / f"scores_cross_{src}_to_{tgt}_H{H}.npz", e=T.e(tte), y=T.y(H, tte),
                            **{k: v[2] for k, v in cand.items()})
        C.log(f"cross {src}->{tgt} H={H}: " + ", ".join(
            f"{k} AP={v['ranking']['ap']:.3f} Z1R@1={v['Z1']['1.0']['recall']:.2f}" for k, v in R.items()))
    C.write_json(C.REPORTS / f"pred_cross_{src}_to_{tgt}.json", res)
    return res


def rolling_folds(d: SysData, n_blocks: int = 10, first_test: int = 5, gap: int = 288):
    """Expanding-window folds over time. Fold k: train < block k-1 (minus gap), val = block k-1, test = block k."""
    bins = d.col("bin")
    lo, hi = d.info["split_bins"]["train"][0], d.info["split_bins"]["test"][1] + 1
    edges = np.linspace(lo, hi, n_blocks + 1).astype(np.int64)
    folds = []
    for k in range(first_test, n_blocks):
        tr = np.flatnonzero(bins < edges[k - 1] - gap)
        va = np.flatnonzero((bins >= edges[k - 1]) & (bins < edges[k] - gap))
        te = np.flatnonzero((bins >= edges[k]) & (bins < edges[k + 1]))
        win = {"val": (int(edges[k - 1]) * C.BIN_S, int(edges[k] - gap) * C.BIN_S),
               "test": (int(edges[k]) * C.BIN_S, int(edges[k + 1]) * C.BIN_S)}
        folds.append((tr, va, te, win))
    return folds


def _ons(d, a, b):
    return d.onsets[(d.onsets >= a) & (d.onsets < b)]


def score_fold(d: SysData, tr, va, te, H: int, models=None, seeds=(0, 1), extra_scores=None, aux: SysData | None = None):
    """Fit every model on one fold; return {model: (val_scores, test_scores)} and per-model info.

    aux: another system whose samples (all of them) are added to the training set of the universal models
    (feature sets without P). Its rows use the same universal columns; PCA stays fitted on this fold's train."""
    from .models import Fitted  # noqa: F401
    pca = SemPCA(d, tr)
    out, info = {}, {}
    for name, fn in BASELINES.items():
        out[name] = (fn(d, va), fn(d, te))
    mats = {}
    for name, (kind, fs) in LEARNED.items():
        if models and name not in models:
            continue
        if fs not in mats:
            mats[fs] = [matrix(d, fs, ix, pca) for ix in (tr, va, te)]
        (Xtr, names), (Xva, _), (Xte, _) = mats[fs]
        ytr = d.y(H, tr)
        if aux is not None and "P" not in fs:
            ai = np.arange(aux.df.height)
            Xa, an = matrix(aux, fs, ai, pca)
            assert an == names, "auxiliary system has different universal columns"
            Xtr, ytr = np.vstack([Xtr, Xa]), np.concatenate([ytr, aux.y(H, ai)])
        m = fit(kind, Xtr, ytr, Xva, d.y(H, va), names, seeds=seeds)
        out[name] = (m.predict(Xva), m.predict(Xte))
        info[name] = {"top_features": m.importance(12), "best_iterations": m.best_iters}
    for name, fn in (extra_scores or {}).items():
        out[name] = fn(d, tr, va, te, H)
    return out, info


ENSEMBLES = {
    "E1_ens_trees_gru": ("M5_lgbm_U", "M5s_lgbm_US", "N1_gru_stat"),
    "E2_ens_all": ("B2_novelty", "M5_lgbm_U", "M5s_lgbm_US", "N1_gru_stat", "N2_xattn"),
}


def ensemble(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Average of per-model ranks, each rank measured against that model's *validation* scores.

    Rank-averaging makes differently scaled models comparable without fitting anything on test data."""
    v_out, t_out = [], []
    for sv, st in pairs:
        ref = np.sort(sv)
        v_out.append(np.searchsorted(ref, sv, side="right") / ref.size)
        t_out.append(np.searchsorted(ref, st, side="right") / ref.size)
    return np.mean(v_out, 0), np.mean(t_out, 0)


def run_rolling(system: str, horizons=(30, 60, 120), n_blocks: int = 10, first_test: int = 5, models=None,
                extra_scores=None, tag: str = "", aux_system: str | None = None) -> dict:
    """Rolling-origin evaluation: 5 test blocks, each predicted by models trained only on earlier data.

    Per fold, scores are calibrated with isotonic regression on that fold's validation block (so probabilities
    from different folds are comparable when pooled) and thresholds are set there for each false-alarm budget.
    """
    from sklearn.isotonic import IsotonicRegression
    d = SysData.load(system)
    aux = SysData.load(aux_system) if aux_system else None
    folds = rolling_folds(d, n_blocks, first_test)
    res = {"experiment": "rolling", "system": system, "folds": [], "horizons": {}}
    for tr, va, te, win in folds:
        res["folds"].append({"train_samples": int(tr.size), "val_samples": int(va.size), "test_samples": int(te.size),
                             "val_onsets": int(_ons(d, *win["val"]).size), "test_onsets": int(_ons(d, *win["test"]).size),
                             "test_start": win["test"][0], "test_end": win["test"][1]})
    for H in horizons:
        H_s = H * 60
        pooled: dict[str, dict] = {}
        infos = []
        for fi, (tr, va, te, win) in enumerate(folds):
            t0 = time.time()
            sc, info = score_fold(d, tr, va, te, H, models, extra_scores=extra_scores, aux=aux)
            for ens_name, members in ENSEMBLES.items():
                if all(m in sc for m in members):
                    sc[ens_name] = ensemble([sc[m] for m in members])
            infos.append(info)
            e_va, y_va, e_te, y_te = d.e(va), d.y(H, va), d.e(te), d.y(H, te)
            ons_va, ons_te = _ons(d, *win["val"]), _ons(d, *win["test"])
            days_va = (win["val"][1] - win["val"][0]) / 86400
            for name, (sv, st) in sc.items():
                P = pooled.setdefault(name, {"e": [], "y": [], "p": [], "alarm": {b: [] for b in BUDGETS}})
                if y_va.min() != y_va.max():
                    iso = IsotonicRegression(out_of_bounds="clip").fit(sv, y_va)
                    p = iso.predict(st)
                else:
                    p = np.full(st.size, y_va.mean())
                P["e"].append(e_te)
                P["y"].append(y_te)
                P["p"].append(p)
                for b in BUDGETS:
                    thr = Mx.threshold_for_budget(e_va, y_va, sv, ons_va, H_s, days_va, b)
                    P["alarm"][b].append(st >= thr)
            C.log(f"rolling {system} H={H} fold {fi}: {time.time() - t0:.0f}s")
        ons = np.concatenate([_ons(d, *w["test"]) for *_, w in folds])
        days = sum((w["test"][1] - w["test"][0]) / 86400 for *_, w in folds)
        day0 = folds[0][3]["test"][0]
        n_days = int(np.ceil((folds[-1][3]["test"][1] - day0) / 86400))
        R = {}
        cat = {name: {"e": np.concatenate(P["e"]), "y": np.concatenate(P["y"]), "p": np.concatenate(P["p"]),
                      "alarm": {b: np.concatenate(v) for b, v in P["alarm"].items()}} for name, P in pooled.items()}
        ref = cat["B0_persistence"]
        for name, P in cat.items():
            r = {"ranking": Mx.ranking(P["y"], P["p"]), "calibration": Mx.calibration(P["y"], P["p"]),
                 "at_budget": {str(b): Mx.at_alarm(P["e"], P["y"], P["alarm"][b], ons, H_s, days) for b in BUDGETS}}
            r["bootstrap_vs_B0_at_1"] = Mx.bootstrap(P["e"], P["y"], P["p"], 0.5, ons, H_s, day0, n_days, reps=400,
                                                    other=(ref["p"], 0.5, ref["alarm"][1.0]), alarm=P["alarm"][1.0])
            R[name] = r
        for name in R:
            if name in infos[-1]:
                R[name]["top_features_last_fold"] = infos[-1][name]["top_features"]
        res["horizons"][str(H)] = R
        res["pooled"] = {"test_onsets": int(ons.size), "test_days": days}
        np.savez_compressed(C.MODELS / f"scores_rolling{tag}_{system}_H{H}.npz", e=cat["B0_persistence"]["e"],
                            y=cat["B0_persistence"]["y"], **{k: v["p"] for k, v in cat.items()},
                            **{f"alarm1_{k}": v["alarm"][1.0] for k, v in cat.items()})
        C.log(f"rolling {system} H={H}: " + ", ".join(
            f"{k} AP={v['ranking']['ap']:.3f} R@1={v['at_budget']['1.0']['recall']:.2f}" for k, v in R.items()))
    C.write_json(C.REPORTS / f"pred_rolling{tag}_{system}.json", res)
    return res


def run_l3(system: str, drop: float = 0.3, seeds=(0, 1, 2), H: int = 60,
           models=("M4_lgbm_P", "M5_lgbm_U", "M5s_lgbm_US", "M6_lgbm_USP")) -> dict:
    """Unseen templates: hide `drop` of the templates during the training period, keep them at test.

    Same single chronological split as run_indomain. Template-count models (P) cannot see the hidden templates
    at all; universal and semantic features still count them through their category and embedding.
    """
    from .features import build
    rows = []

    def test_ap(name: str, d: SysData) -> float:
        tr, va, te = d.idx("train"), d.idx("val"), d.idx("test")
        pca = SemPCA(d, tr)
        kind, fs = LEARNED[name]
        (Xtr, names), (Xva, _), (Xte, _) = (matrix(d, fs, ix, pca) for ix in (tr, va, te))
        m = fit(kind, Xtr, d.y(H, tr), Xva, d.y(H, va), names, seeds=(0,))
        return Mx.ranking(d.y(H, te), m.predict(Xte))["ap"]

    full = SysData.load(system)
    ref = {m: test_ap(m, full) for m in models}
    for m in models:
        rows.append({"variant": "all templates seen", "model": m, "ap": ref[m], "delta": 0.0})
    for s in seeds:
        name = f"{system}_drop{int(round(drop * 100))}s{s}"
        if not (C.FEATURES / f"{name}_samples.parquet").exists():
            build(system, drop, s)
        d = SysData.load(name)
        for m in models:
            ap_ = test_ap(m, d)
            rows.append({"variant": f"{int(drop * 100)}% hidden, seed {s}", "model": m, "ap": ap_, "delta": ap_ - ref[m]})
            C.log(f"L3 {name} {m}: AP {ap_:.3f} (ref {ref[m]:.3f})")
    res = {"experiment": "l3_unseen_templates", "system": system, "horizon": H, "drop": drop, "rows": rows,
           "test_base_rate": float(full.y(H, full.idx("test")).mean())}
    C.write_json(C.REPORTS / "pred_l3_templates.json", res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["indomain", "cross", "rolling", "rolling_aux", "rolling_ens", "l3"])
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS_DEFAULT))
    a = ap.parse_args()
    if a.kind == "indomain":
        for s in a.systems:
            run_indomain(s, tuple(a.horizons))
    elif a.kind == "rolling":
        for s in a.systems:
            run_rolling(s, tuple(a.horizons))
    elif a.kind == "rolling_ens":       # full model set incl. neural + ensembles in one process
        from .neural import NeuralScorer
        for s in a.systems:
            run_rolling(s, tuple(a.horizons), extra_scores=NeuralScorer(s).fns(), tag="_ens")
    elif a.kind == "rolling_aux":       # rolling_aux <target> <aux>: universal models also trained on <aux>
        run_rolling(a.systems[0], tuple(a.horizons), models=["M3_logreg_U", "M3s_logreg_US", "M5_lgbm_U", "M5s_lgbm_US"],
                    tag=f"_aux_{a.systems[1]}", aux_system=a.systems[1])  # pass --horizons 30 60 120 360
    elif a.kind == "l3":
        run_l3(a.systems[0], H=a.horizons[0])
    else:
        run_cross(a.systems[0], a.systems[1], tuple(a.horizons))
