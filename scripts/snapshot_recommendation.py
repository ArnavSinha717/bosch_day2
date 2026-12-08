"""Save what the recommendation routes return at three fixed BGL moments, to prove a code change kept the output.

    python scripts/snapshot_recommendation.py OUT.json
    python scripts/snapshot_recommendation.py OUT.json --compare BEFORE.json   # exit 1 when anything differs

Reads reports/demo_cases.json for the moments: the first replay moment after the onset of the BGL incident that
was warned earliest, one hour before the missed incident, and the false alarm. At each moment it calls, through
the real HTTP app, /api/actions, /api/agents/run?agent=recommendation and the recommendation step of
/api/agents/run?agent=pipeline. Timing fields ("ms") are left out because they change on every run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.server import app  # noqa: E402
from lp2 import common as C  # noqa: E402

SYSTEM = "bgl"
HORIZON = 120          # the dashboard's default forecast horizon
BIN_S = 300            # replay moments sit on the 5-minute grid
TIMING_KEYS = {"ms"}


def fixed_moments() -> dict[str, int]:
    """The three BGL demo moments, on the replay grid."""
    cases = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))[SYSTEM]["cases"]
    warned = max((case for case in cases if case["kind"] == "warned"), key=lambda case: case["first_alarm_lead_min"])
    missed = next(case for case in cases if case["kind"] == "missed")
    false_alarm = next(case for case in cases if case["kind"] == "false_alarm")
    return {"warned_incident_onset": warned["incident"]["onset"] // BIN_S * BIN_S + BIN_S,
            "missed_incident_1h_before": missed["card_1h_before"]["at"] // BIN_S * BIN_S,
            "false_alarm": false_alarm["at"] // BIN_S * BIN_S}


def without_timing(value):
    """The same JSON value with every timing field removed."""
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def snapshot() -> dict:
    """Route outputs at every fixed moment, without timing fields."""
    client = TestClient(app)
    out = {}
    for name, moment in fixed_moments().items():
        params = {"system": SYSTEM, "asof": moment, "horizon": HORIZON}
        actions = client.get("/api/actions", params=params)
        agent = client.get("/api/agents/run", params={**params, "agent": "recommendation"})
        pipeline = client.get("/api/agents/run", params={**params, "agent": "pipeline"})
        for response in (actions, agent, pipeline):
            response.raise_for_status()
        out[name] = {"asof": moment, "actions": actions.json(), "recommendation_agent": agent.json(),
                     "pipeline_recommendation": pipeline.json()["recommendation"]}
    return without_timing(out)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    result = snapshot()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {sys.argv[1]}: {', '.join(f'{name} {moment['asof']}' for name, moment in result.items())}")
    if "--compare" not in sys.argv:
        return 0
    before = json.loads(Path(sys.argv[sys.argv.index("--compare") + 1]).read_text(encoding="utf-8"))
    same = before == result
    print("identical to the earlier snapshot" if same else "DIFFERENT from the earlier snapshot")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
