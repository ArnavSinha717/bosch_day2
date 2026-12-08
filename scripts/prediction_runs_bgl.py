"""Run the Prediction Agent (through the LangGraph pipeline) at BGL replay times taken from reports/demo_cases.json
and write what it said to reports/prediction_runs_bgl.json (used by docs/PREDICTION.md).

    python scripts/prediction_runs_bgl.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import time
from app.agents.base import Ctx
from app.agents.pipeline import run_pipeline
from app import store
cases = json.load(open(store.C.REPORTS / "demo_cases.json"))["bgl"]["cases"]
warned = next(c for c in cases if c["kind"] == "warned" and c["incident"]["label"] == "APPSEV")
missed = next(c for c in cases if c["kind"] == "missed")
warned2 = next(c for c in cases if c["kind"] == "warned" and c["incident"]["label"] == "KERNTERM")
fa = next(c for c in cases if c["kind"] == "false_alarm")
pick = {"warned": {**warned["incident"], "lead_min": warned["first_alarm_lead_min"]}, "missed": missed["incident"], "warned_kernterm": {**warned2["incident"], "lead_min": warned2["first_alarm_lead_min"]},
        "false_alarm": {"at": fa["at"], "tier": fa["card"].get("tier"), "probability": fa["card"].get("probability")}}
times = {"warned_kernterm": warned2["card_1h_before"]["at"], "warned": warned["card_1h_before"]["at"], "missed": missed["card_1h_before"]["at"], "false_alarm": fa["at"]}
out = {}
for k, t in times.items():
    t0 = time.time()
    r = run_pipeline(Ctx(system="bgl", asof=int(t)))
    p = r["prediction"]
    o = p["output"]
    w = o.get("watchlist") or {}
    out[k] = {"case": pick[k], "asof": int(t), "asof_utc": store._fmt(int(t)), "status": p["status"], "headline": p["headline"],
              "findings": p["findings"], "tier": o.get("tier"), "probability": o.get("probability"),
              "confidence": (o.get("confidence") or {}).get("text"), "patterns": [x["name"] for x in o.get("patterns", [])],
              "time_to_incident": (o.get("time_to_incident") or {}).get("text"),
              "consistency": o.get("consistency"),
              "watchlist_at": w.get("at"), "watchlist_period": w.get("period"),
              "watchlist_top3": [(n["node"], n["tier"], n["hit_rate"], n["hit_rate_val"], n["reasons"]) for n in w.get("nodes", [])[:3]],
              "watch_after_asof": bool(w.get("at") is not None and w["at"] >= t),
              "tools": [(x["tool"], x["status"], x["result"]) for x in p["trace"]], "seconds": round(time.time() - t0, 1)}
store.C.write_json(store.C.REPORTS / "prediction_runs_bgl.json", out)
for k, v in out.items():
    print(f"== {k} asof {v['asof_utc']} ({v['seconds']}s) status={v['status']}")
    print("  ", v["headline"])
    for f in v["findings"]: print("   -", f)
    print("   tools:", v["tools"])
    print("   consistency:", v["consistency"])
