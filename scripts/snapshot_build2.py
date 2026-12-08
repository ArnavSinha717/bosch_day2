"""Snapshot of what the prediction routes and the Prediction Agent return at fixed BGL replay times, without timing
fields and with evidence lists in a fixed order. Used to prove that a readability change did not change any output.

Run: python scripts/snapshot_build2.py           writes reports/snapshot_build2.json
     python scripts/snapshot_build2.py --check   compares a fresh snapshot with that file and lists every difference
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.server import app  # noqa: E402
from lp2 import common as C  # noqa: E402

SYSTEM = "bgl"
PATTERN_MOMENT = 1133314559                                 # 2005-11-30 01:35:59 UTC: a pattern warning is active
HORIZONS = (30, 60, 120, 360)
WINDOW_S = 6 * 3600                                          # the agents' default window before the replay time
TIMING_KEYS = {"ms", "seconds"}
UNORDERED_KEYS = {"evidence"}   # store.evidence (not part of this build) orders equal scores by polars group_by
                                # order, which changes from run to run; these lists are compared as sorted lists
SNAPSHOT_PATH = C.REPORTS / "snapshot_build2.json"


def moments() -> dict[str, int]:
    """Three fixed moments from reports/demo_cases.json, chosen as scripts/prediction_runs_bgl.py does (the card an
    hour before a warned APPSEV and a warned KERNTERM incident, and a false alarm), plus the pattern-warning moment."""
    cases = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))[SYSTEM]["cases"]
    warned_appsev = next(c for c in cases if c["kind"] == "warned" and c["incident"]["label"] == "APPSEV")
    warned_kernterm = next(c for c in cases if c["kind"] == "warned" and c["incident"]["label"] == "KERNTERM")
    false_alarm = next(c for c in cases if c["kind"] == "false_alarm")
    return {"warned_appsev": int(warned_appsev["card_1h_before"]["at"]),
            "warned_kernterm": int(warned_kernterm["card_1h_before"]["at"]),
            "false_alarm": int(false_alarm["at"]),
            "pattern_warning": PATTERN_MOMENT}


def normalised(value):
    """The same JSON value with every timing field removed and every evidence list sorted, at any depth."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in TIMING_KEYS:
                continue
            item = normalised(item)
            if key in UNORDERED_KEYS and isinstance(item, list):
                item = sorted(item, key=lambda x: json.dumps(x, sort_keys=True))
            out[key] = item
        return out
    if isinstance(value, list):
        return [normalised(v) for v in value]
    return value


def snapshot() -> dict:
    """Every route and agent output of this part at every moment."""
    client = TestClient(app)

    def get(path: str, part: str | None = None, **params) -> dict:
        response = client.get(path, params=params)
        body = response.json()
        return {"status": response.status_code, "body": normalised(body[part] if part else body)}

    out = {}
    for name, asof in moments().items():
        out[name] = {
            "asof": asof,
            "node_watchlist": get("/api/node_watchlist", system=SYSTEM, asof=asof),
            "pattern_warnings": get("/api/pattern_warnings", system=SYSTEM, asof=asof),
            "risk_brief": get("/api/risk_brief", system=SYSTEM, t=asof),
            "risk_at": {h: get("/api/risk_at", system=SYSTEM, horizon=h, t=asof) for h in HORIZONS},
            "risk_series": get("/api/risk_series", system=SYSTEM, horizon=120, start=asof - WINDOW_S, end=asof, asof=asof),
            "prediction_agent": get("/api/agents/run", agent="prediction", system=SYSTEM, asof=asof),
            "pipeline_prediction": get("/api/agents/run", part="prediction", agent="pipeline", system=SYSTEM, asof=asof),
        }
    return json.loads(json.dumps(out, sort_keys=True, default=str))


def differences(a, b, path: str = "") -> list[str]:
    """Paths at which two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += differences(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {json.dumps(a)[:120]} != {json.dumps(b)[:120]}"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fresh = snapshot()
    if not args.check:
        SNAPSHOT_PATH.write_text(json.dumps(fresh, indent=1, sort_keys=True), encoding="utf-8")
        print(f"wrote {SNAPSHOT_PATH} ({len(fresh)} moments)")
        sys.exit(0)
    saved = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    diffs = differences(saved, fresh)
    print("snapshot identical" if not diffs else f"{len(diffs)} difference(s):\n" + "\n".join(diffs[:50]))
    sys.exit(1 if diffs else 0)
