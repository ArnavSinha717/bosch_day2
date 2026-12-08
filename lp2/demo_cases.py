"""Pick demo cases: incidents the model warned about in advance (out-of-sample), with their risk cards.

    python -m lp2.demo_cases

From the replay data (rolling test predictions, 1-false-alarm/day thresholds), for each system: incidents whose
first alarm came 30-120 min before the onset. For each, the risk card from the final model one hour before.
Also one missed incident and one false alarm per system, so the demo can show the limits honestly.
Writes day2/reports/demo_cases.json.
"""
from __future__ import annotations

import json

import numpy as np

from . import common as C
from .serve import risk

MODEL = "M5s_lgbm_US"
H = 120


def run() -> dict:
    out = {}
    for system in C.SYSTEMS:
        r = json.loads((C.REPORTS / f"replay_{system}_H{H}.json").read_text(encoding="utf-8"))
        e = np.array(r["e"])
        al = np.array(r["alarm_at_1_per_day"][MODEL]).astype(bool)
        y = np.array(r["y"])
        hits, misses = [], []
        for inc in r["incidents"]:
            o = inc["onset"]
            w = (e >= o - H * 60) & (e < o) & al
            if w.any():
                lead = (o - e[w].min()) / 60
                if 30 <= lead <= 120:
                    hits.append((inc, lead))
            else:
                misses.append(inc)
        cases = []
        seen = set()
        for inc, lead in sorted(hits, key=lambda t: -t[1]):
            if inc["label"] in seen and len(cases) >= 3:
                continue
            seen.add(inc["label"])
            card = risk(system, inc["onset"] - 3600, H)
            cases.append({"kind": "warned", "incident": inc, "first_alarm_lead_min": round(lead, 0), "card_1h_before": card})
            if len(cases) >= 5:
                break
        if misses:
            inc = misses[0]
            cases.append({"kind": "missed", "incident": inc, "card_1h_before": risk(system, inc["onset"] - 3600, H)})
        fa = np.flatnonzero(al & (y == 0))
        if fa.size:
            t = int(e[fa[len(fa) // 2]])
            cases.append({"kind": "false_alarm", "at": t, "card": risk(system, t, H)})
        out[system] = {"model": MODEL, "horizon_min": H, "warned_incidents": len(hits), "incidents": len(r["incidents"]),
                       "cases": cases}
        C.log(f"demo {system}: {len(hits)} of {len(r['incidents'])} incidents warned 30-120 min ahead; {len(cases)} cases")
    C.write_json(C.REPORTS / "demo_cases.json", out)
    return out


if __name__ == "__main__":
    run()
