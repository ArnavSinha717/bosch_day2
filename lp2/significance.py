"""Paired significance against the *strongest* baseline, from the saved out-of-sample rolling predictions.

    python -m lp2.significance

For each system and horizon: the best baseline is the B* model with the highest recall at the 1-false-alarm-
per-day threshold. Every other model is compared with it on the same 500 day-level bootstrap resamples:
95% CI of (recall difference) and (AP difference). A model "beats the best baseline" only if the recall CI
lies above 0. Writes day2/reports/significance_<system>.json.
"""
from __future__ import annotations

import json

import numpy as np

from . import common as C
from . import metrics as Mx
from .data import SysData


def run(system: str, horizons=(30, 60, 120, 360), tag: str = "") -> dict:
    rep = json.loads((C.REPORTS / f"pred_rolling{tag}_{system}.json").read_text(encoding="utf-8"))
    d = SysData.load(system)
    wins = [(f["test_start"], f["test_end"]) for f in rep["folds"]]
    ons = np.concatenate([d.onsets[(d.onsets >= a) & (d.onsets < b)] for a, b in wins])
    day0 = wins[0][0]
    n_days = int(np.ceil((wins[-1][1] - day0) / 86400))
    out = {"system": system, "horizons": {}}
    for H in horizons:
        p = C.MODELS / f"scores_rolling{tag}_{system}_H{H}.npz"
        if not p.exists():
            continue
        z = dict(np.load(p))
        pn = C.MODELS / f"scores_rolling_neural_{system}_H{H}.npz"
        if pn.exists() and not tag:
            zn = np.load(pn)
            if np.array_equal(zn["e"], z["e"]):
                for k in zn.files:
                    if k.startswith(("N", "alarm1_N")):
                        z[k] = zn[k]
        e, y = z["e"].astype(np.int64), z["y"].astype(int)
        models = [k for k in z if not k.startswith(("alarm1_", "e", "y"))]
        rec = {m: Mx.at_alarm(e, y, z[f"alarm1_{m}"].astype(bool), ons, H * 60, 1.0)["recall"] for m in models}
        base = max((m for m in models if m.startswith("B")), key=lambda m: rec[m])
        R = {"best_baseline": base, "best_baseline_recall_at_1": rec[base], "models": {}}
        for m in models:
            if m == base:
                continue
            b = Mx.bootstrap(e, y, z[m], 0.5, ons, H * 60, day0, n_days, reps=500, seed=1,
                             other=(z[base], 0.5, z[f"alarm1_{base}"].astype(bool)), alarm=z[f"alarm1_{m}"].astype(bool))
            R["models"][m] = {"recall_at_1": rec[m], "d_recall_ci": b.get("d_recall"), "d_ap_ci": b.get("d_ap"),
                              "beats_best_baseline_recall": bool(b.get("d_recall") and b["d_recall"][0] > 0),
                              "beats_best_baseline_ap": bool(b.get("d_ap") and b["d_ap"][0] > 0)}
        out["horizons"][str(H)] = R
        winners = [m for m, v in R["models"].items() if v["beats_best_baseline_recall"] or v["beats_best_baseline_ap"]]
        C.log(f"significance {system} H={H}: best baseline {base} ({rec[base]:.2f}); significant: {winners}")
    C.write_json(C.REPORTS / f"significance{tag}_{system}.json", out)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=list(C.SYSTEMS))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for s in a.systems:
        run(s, tag=a.tag)
