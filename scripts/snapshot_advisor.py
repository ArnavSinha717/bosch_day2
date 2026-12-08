"""Snapshot of everything Build 4 owns, for proving that a readability change changed nothing.

At three BGL moments from reports/demo_cases.json, saves the JSON of the Advisor routes (/api/advisor/suggest, and
/api/advisor/ask for a fixed list of questions, live, so no precomputed answer is used), the agents catalog, and
the case file at each moment. It also saves the passages that `python -m app.advisor.index` would write. Timing
fields are left out. Runs with no language-model key, so the rules answer.

    LP2_DATA=bundle python scripts/snapshot_advisor.py OUT.json      # take a snapshot
    cmp before.json after.json                                       # compare two snapshots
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

from app.advisor import index  # noqa: E402
from app.advisor.casefile import case_file  # noqa: E402
from app.server import app  # noqa: E402

FIVE_MIN = 300
TIMING_KEYS = {"ms", "pipeline_ms", "elapsed_ms", "duration_ms", "took_ms"}
QUESTIONS = ["What's with your logs?", "Is this a normal spike?", "Why was this rejected?", "Why did this happen?",
             "Why is risk high?", "What happens next?", "How long do we have?", "What should I do first?",
             "Has this happened before?", "How reliable is this?", "What would change this conclusion?",
             "Why is CPU high?", "Restart the node", "Give me the short version."]


def moments() -> dict[str, int]:
    """Three replay times: just after the first warned incident began, 1 h before the missed one, the false alarm."""
    cases = json.loads((REPO / "reports" / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    warned = next(c for c in cases if c["kind"] == "warned")
    missed = next(c for c in cases if c["kind"] == "missed")
    false_alarm = next(c for c in cases if c["kind"] == "false_alarm")
    return {"warned_after_onset": (warned["incident"]["onset"] // FIVE_MIN + 2) * FIVE_MIN,
            "missed_1h_before": missed["card_1h_before"]["at"],
            "false_alarm": false_alarm["at"]}


def without_timing(value):
    """The value with every timing field removed, recursively."""
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


def get(client: TestClient, route: str, **params) -> dict:
    response = client.get(route, params=params)
    return {"status": response.status_code, "body": without_timing(response.json())}


def snapshot_moment(client: TestClient, t: int) -> dict:
    asked = {q: get(client, "/api/advisor/ask", system="bgl", asof=t, question=q, live=True) for q in QUESTIONS}
    return {"suggest": get(client, "/api/advisor/suggest", system="bgl", asof=t),
            "ask": asked,
            "case_file": without_timing(case_file("bgl", t))}


def main() -> None:
    out = Path(sys.argv[1])
    client = TestClient(app)
    snapshot = {"moments": moments(),
                "agents": get(client, "/api/agents"),
                "passages_built": index.build(),
                "by_moment": {name: snapshot_moment(client, t) for name, t in moments().items()}}
    out.write_text(json.dumps(snapshot, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
