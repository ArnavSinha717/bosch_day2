"""Replay data for the dashboard: risk over time on the held-out (rolling) test period, alarms, real incidents.

    python -m lp2.replay

For each system and horizon, takes the pooled out-of-sample predictions saved by `experiments.run_rolling`
(every score comes from a model that never saw that period) and writes
    day2/reports/replay_<system>_H<H>.json
with: sample times, calibrated probability per model (B2 novelty baseline, M5s, M6, and N2 when present),
alarms at the 1-false-alarm-per-day threshold, and incident onsets with their label and size.
"""
from __future__ import annotations

import numpy as np

from . import common as C

MODELS = ("B2_novelty", "M5_lgbm_U", "M5s_lgbm_US", "M6_lgbm_USP", "N2_xattn")


def build(system: str, H: int) -> dict | None:
    import polars as pl
    p = C.MODELS / f"scores_rolling_{system}_H{H}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    out = {"system": system, "horizon_min": H, "e": z["e"].astype(int).tolist(), "y": z["y"].astype(int).tolist(),
           "prob": {}, "alarm_at_1_per_day": {}}
    for m in MODELS:
        if m in z:
            out["prob"][m] = np.round(z[m], 4).tolist()
            out["alarm_at_1_per_day"][m] = z[f"alarm1_{m}"].astype(int).tolist()
    pn = C.MODELS / f"scores_rolling_neural_{system}_H{H}.npz"
    if pn.exists():
        zn = np.load(pn)
        if "N2_xattn" in zn and len(zn["e"]) == len(z["e"]):
            out["prob"]["N2_xattn"] = np.round(zn["N2_xattn"], 4).tolist()
            out["alarm_at_1_per_day"]["N2_xattn"] = zn["alarm1_N2_xattn"].astype(int).tolist()
    inc = pl.read_parquet(C.FEATURES / f"{system}_incidents.parquet").filter(pl.col("significant"))
    alerts = pl.read_parquet(C.BINS / f"{system}_alerts.parquet").sort(["ts", "line_no"])
    a_ts = alerts["ts"].to_numpy()
    lab = alerts["label"].to_list()
    ln = alerts["line_no"].to_numpy()
    lo, hi = int(z["e"].min()), int(z["e"].max()) + H * 60
    rows = []
    for r in inc.filter((pl.col("start") >= lo) & (pl.col("start") <= hi)).iter_rows(named=True):
        k = int(np.searchsorted(a_ts, r["start"]))
        rows.append({"onset": r["start"], "end": r["end"], "lines": r["lines"], "label": lab[k], "first_line_no": int(ln[k])})
    out["incidents"] = rows
    C.write_json(C.REPORTS / f"replay_{system}_H{H}.json", out)
    C.log(f"replay {system} H={H}: {len(out['e'])} samples, {len(rows)} incidents, models {list(out['prob'])}")
    return out


if __name__ == "__main__":
    for s in C.SYSTEMS:
        for H in (30, 60, 120, 360):
            build(s, H)
