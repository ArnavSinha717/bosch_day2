"""Score the Skeptic on the test period. This is the only Skeptic code that reads labels.

    python -m app.skeptic report bgl                    # writes reports/day1_skeptic_<system>.json

For the dashboard's default detector of a system (Day 1 review scope: BGL), over the detector's test period, it compares three sets of
regions: before the Skeptic (every region), after it (confirmed + downgraded) and confirmed only.
    regions            number of regions
    alert_bin_share    share of the flagged bins inside those regions that contain at least one alert line
                       (the benchmark label; the same "alert bin" the detectors are scored against)
    incidents_caught   share of the labelled incidents in the test period that at least one region overlaps

Incidents come from the project's own incident table (alert bursts of 10+ alert lines after 30 quiet minutes,
`lp2.features.incidents`), as served to the dashboard in `ui/<system>_replay_H120_meta.json`.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from app import skeptic as SK
from app import store
from lp2 import common as C
from lp2.uidata import UI

BIN = SK.BIN
SETS = {"before": SK.VERDICTS, "after": ("confirmed", "downgraded"), "confirmed_only": ("confirmed",)}


def _incidents(system: str, t0: int, t1: int) -> list[dict]:
    meta = json.loads((UI / f"{system}_replay_H120_meta.json").read_text(encoding="utf-8"))
    rows = [o for o in meta["onsets"] if t0 <= o["onset"] < t1]
    return [{"start": o["onset"] // BIN * BIN, "end": o["end"] // BIN * BIN + BIN, "lines": o["lines"]} for o in rows]


def report(system: str) -> dict:
    am = store.anomaly_models(system)
    model = am["default"]
    df, meta = store._detect(system)
    t0, t1 = meta["test"]
    res = store.anomalies(system, model, t0, t1, None, limit=10**9)
    SK.review(system, res, t1)                       # the Skeptic sees no labels; regions end before t1
    regs = res["regions"]

    # ---------------- labels are read from here on, only to score what the Skeptic already decided
    b, sc, alert = df["bin"].to_numpy(), df[model].to_numpy(), df["alert"].to_numpy().astype(bool)
    thr = meta["detectors"][model]["threshold"]
    for r in regs:
        i, j = np.searchsorted(b, r["start"] // BIN), np.searchsorted(b, r["end"] // BIN)
        k = i + np.flatnonzero(sc[i:j] >= thr)
        r["_flag_alert"] = alert[k]
    test = (b >= t0 // BIN) & (b < t1 // BIN)
    all_flagged = int((sc[test] >= thr).sum())
    assert sum(r["_flag_alert"].size for r in regs) == all_flagged, "regions must cover every flagged test bin"
    inc = _incidents(system, t0, t1)
    info = json.loads((C.REPORTS / f"features_{system}.json").read_text(encoding="utf-8"))
    assert len(inc) == info["onsets_per_split"]["test"], "incident table differs from the published test onsets"

    def score(keep: tuple) -> dict:
        rs = [r for r in regs if r["verdict"] in keep]
        fl = np.concatenate([r["_flag_alert"] for r in rs]) if rs else np.zeros(0, bool)
        caught = sum(any(r["start"] < o["end"] and r["end"] > o["start"] for r in rs) for o in inc)
        return {"regions": len(rs), "flagged_bins": int(fl.size), "alert_bins": int(fl.sum()),
                "alert_bin_share": round(float(fl.mean()), 6) if fl.size else None,
                "incidents_caught": int(caught), "incidents": len(inc),
                "incident_share": round(caught / len(inc), 6) if inc else None}

    out = {"system": system, "detector": model, "detector_name": store.DETECTOR_NAMES[model],
           "default_rule": am.get("default_rule", "highest average precision on the test period"),
           "test_period": [t0, t1], "threshold": thr,
           "test_bins": int(test.sum()), "test_alert_bin_share": round(float(alert[test].mean()), 6),
           "config": SK.CONFIG, "rule": SK.RULE,
           "verdicts": {v: sum(r["verdict"] == v for r in regs) for v in SK.VERDICTS},
           "checks_passed": {k: sum(r["skeptic_checks"][k] for r in regs)
                             for k in ("persistence", "agreement", "daily_rhythm", "noise")},
           **{name: score(keep) for name, keep in SETS.items()},
           "by_verdict": {v: score((v,)) for v in SK.VERDICTS},
           "incident_source": f"ui/{system}_replay_H120_meta.json onsets (lp2.features incident table, significant "
                              "bursts) with onset in the test period; caught = a region overlaps [onset, end]",
           "examples": []}
    for v in SK.VERDICTS:                            # the strongest region of each verdict, for docs/DAY1.md
        rs = [r for r in regs if r["verdict"] == v]
        if rs:
            r = max(rs, key=lambda r: (r["strength"] or 0, r["bins"]))
            out["examples"].append({k: r[k] for k in ("start", "end", "peak_t", "bins", "strength", "verdict",
                                                      "skeptic_checks", "skeptic_notes")}
                                   | {"alert_bins": int(r["_flag_alert"].sum()), "flagged_bins": int(r["_flag_alert"].size)})
    C.write_json(C.REPORTS / f"day1_skeptic_{system}.json", out)
    return out


def main(argv: list[str]) -> int:
    if not argv or argv[0] != "report":
        print(__doc__)
        return 2
    for s in argv[1:] or ["bgl"]:
        r = report(s)
        print(f"{s}: {r['detector_name']} ({r['test_bins']:,} test bins, alert bin rate {r['test_alert_bin_share']:.1%})")
        print(f"  {'set':<15}{'regions':>8}{'alert share of flagged bins':>30}{'incidents caught':>20}")
        for name in SETS:
            x = r[name]
            a = "-" if x["alert_bin_share"] is None else f"{x['alert_bin_share']:.1%}"
            print(f"  {name:<15}{x['regions']:>8}{a:>30}{x['incidents_caught']:>12}/{x['incidents']} "
                  f"({(x['incident_share'] or 0):.0%})")
        print(f"  verdicts {r['verdicts']}  checks passed {r['checks_passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
