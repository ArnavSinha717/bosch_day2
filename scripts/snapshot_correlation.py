"""Snapshot of everything Build 1 owns, for proving that a readability change changed nothing.

At three BGL moments from reports/demo_cases.json, saves the JSON of the routes backed by the store functions this
build owns (/api/groups, /api/group, /api/evidence_graph), the agent routes (/api/agents, /api/agents/run for the
correlation agent and the whole pipeline) and the original Correlation Agent (app/agents/correlation.py). Timing
fields are left out. Runs with no language-model key, so the rule controller decides.

    LP2_DATA=bundle python scripts/snapshot_correlation.py OUT.json        # take a snapshot
    cmp before.json after.json                                             # compare two snapshots
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
for _name in ("GROQ_API_KEY", "GEMINI_API_KEY"):      # the snapshot is of the no-key path
    os.environ[_name] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.agents import correlation as original_correlation  # noqa: E402
from app.agents.base import Ctx  # noqa: E402
from app.server import app  # noqa: E402

FIVE_MIN = 300
WINDOW_S = 6 * 3600              # the dashboard's default window: 6 h before the replay time
TOP_GROUPS = 3
TIMING_KEYS = {"ms", "elapsed_ms", "duration_ms", "took_ms"}


def moments() -> dict[str, int]:
    """Three replay times on 5-minute boundaries: after the first and third BGL demo incidents, and one hour after the
    onset of the latest one (where the investigation looks back)."""
    cases = json.loads((REPO / "reports" / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    incidents = [c["incident"] for c in cases if c.get("incident")]
    return {"after_first_incident": -(-incidents[0]["end"] // FIVE_MIN) * FIVE_MIN,
            "after_third_incident": -(-incidents[2]["end"] // FIVE_MIN) * FIVE_MIN,
            "lookback_case": (max(i["onset"] for i in incidents) + 3600) // FIVE_MIN * FIVE_MIN}


def without_timing(value):
    """The value with every timing field removed, recursively."""
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


def without_unstable_prediction_evidence(pipeline: dict) -> dict:
    """The Prediction Agent (Build 2) picks its top evidence templates among ties differently from run to run, so
    those two lists are replaced by their lengths; the rest of its output is compared as is."""
    prediction = pipeline.get("body", {}).get("prediction")
    if prediction:
        prediction["evidence"] = {"count": len(prediction.get("evidence", []))}
        output = prediction.get("output", {})
        output["evidence"] = {"count": len(output.get("evidence", []))}
    return pipeline


def get(client: TestClient, route: str, **params) -> dict:
    response = client.get(route, params=params)
    return {"status": response.status_code, "body": without_timing(response.json())}


def snapshot_moment(client: TestClient, t: int) -> dict:
    window = {"system": "bgl", "start": t - WINDOW_S, "end": t, "asof": t}
    groups = get(client, "/api/groups", **window)
    keys = [g["key"] for g in groups["body"].get("shown", [])[:TOP_GROUPS]]
    original = original_correlation.run(Ctx(system="bgl", asof=t))
    return {
        "groups": groups,
        "group": {k: get(client, "/api/group", key=k, **window) for k in keys},
        "evidence_graph": {k: get(client, "/api/evidence_graph", key=k, **window) for k in keys},
        "agent_correlation": get(client, "/api/agents/run", agent="correlation", system="bgl", asof=t),
        "pipeline": without_unstable_prediction_evidence(get(client, "/api/agents/run", agent="pipeline", system="bgl", asof=t)),
        "original_correlation_agent": without_timing(original),
    }


def main() -> None:
    out_path = Path(sys.argv[1])
    client = TestClient(app)
    snapshot = {"catalog": get(client, "/api/agents")}
    for name, t in moments().items():
        snapshot[name] = {"t": t, **snapshot_moment(client, t)}
    out_path.write_text(json.dumps(snapshot, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
