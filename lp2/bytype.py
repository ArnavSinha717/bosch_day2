"""Which incident types get predicted? Recall per alert label from the pooled rolling (out-of-sample) alarms.

    python -m lp2.bytype

For each system and horizon, each incident in the pooled test blocks is labelled with the alert category of its
first line, and marked detected if the model alarmed in the H minutes before it (1 false alarm/day threshold).
Writes day2/reports/bytype_<system>.json.
"""
from __future__ import annotations

import json

import numpy as np

from . import common as C
from . import metrics as Mx
from .data import SysData

MODELS = ("B2_novelty", "M5s_lgbm_US", "M6_lgbm_USP", "N1_gru_stat", "N2_xattn")


def run(system: str, horizons=(60, 120, 360)) -> dict:
    import polars as pl
    rep = json.loads((C.REPORTS / f"pred_rolling_{system}.json").read_text(encoding="utf-8"))
    d = SysData.load(system)
    wins = [(f["test_start"], f["test_end"]) for f in rep["folds"]]
    ons = np.concatenate([d.onsets[(d.onsets >= a) & (d.onsets < b)] for a, b in wins])
    alerts = pl.read_parquet(C.BINS / f"{system}_alerts.parquet").sort(["ts", "line_no"])
    a_ts, lab = alerts["ts"].to_numpy(), np.array(alerts["label"].to_list())
    labels = lab[np.searchsorted(a_ts, ons)]
    out = {"system": system, "incidents_by_type": dict(zip(*np.unique(labels, return_counts=True))), "horizons": {}}
    out["incidents_by_type"] = {k: int(v) for k, v in out["incidents_by_type"].items()}
    for H in horizons:
        p = C.MODELS / f"scores_rolling_{system}_H{H}.npz"
        if not p.exists():
            continue
        z = dict(np.load(p))
        pn = C.MODELS / f"scores_rolling_neural_{system}_H{H}.npz"
        if pn.exists():
            zn = np.load(pn)
            if np.array_equal(zn["e"], z["e"]):
                z.update({k: zn[k] for k in zn.files if k.startswith(("N", "alarm1_N"))})
        e = z["e"].astype(np.int64)
        R = {}
        for m in MODELS:
            if f"alarm1_{m}" not in z:
                continue
            det, lead, pred = Mx.onset_hits(e, z[f"alarm1_{m}"].astype(bool), ons, H * 60)
            R[m] = {t: {"incidents": int((labels == t).sum()), "detected": int(det[labels == t].sum()),
                        "predictable": int(pred[labels == t].sum())} for t in np.unique(labels)}
        out["horizons"][str(H)] = R
    C.write_json(C.REPORTS / f"bytype_{system}.json", out)
    C.log(f"bytype {system}: {out['incidents_by_type']}")
    return out


if __name__ == "__main__":
    for s in C.SYSTEMS:
        run(s)
