"""Write playbook/validation.csv: 20 predicted BGL incidents with the playbook entry the matcher chose for each and
an empty column for a person to write the entry they judge correct.

    python scripts/make_playbook_validation.py            # refuses to overwrite (the file holds the team's answers)
    python scripts/make_playbook_validation.py --force

Reads the forecast replay (the alarm flag of every 5-minute sample; incident labels are never read) and the
Recommendation Agent's cards at each chosen moment. A predicted incident is the first alarm of a run of alarms
(runs split at 30-minute gaps, as on the risk chart). The 20 runs are spread evenly over the replay, and each row
is the highest-priority card linked to the forecast at that moment (the top card when none is linked).
Score the filled-in file with scripts/playbook_match_rate.py.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import store  # noqa: E402
from app.agents import recommendation  # noqa: E402
from app.agents.base import Ctx  # noqa: E402
from app.recommend.match import PLAYBOOK_DIR  # noqa: E402

SYSTEM = "bgl"
HORIZON = 120          # the dashboard's default forecast horizon
CASES = 20             # enough to see a pattern of disagreement, few enough to judge in one sitting
VALIDATION_CSV = PLAYBOOK_DIR / "validation.csv"
COLUMNS = ["case", "system", "asof", "asof_utc", "horizon_min", "forecast_tier", "forecast_probability",
           "issue_category", "issue_title", "issue_component", "top_log_template", "matched_entry", "match_step",
           "similarity", "correct_entry", "reviewer_note"]


def alarm_run_starts(system: str, horizon: int) -> list[int]:
    """First alarm of every run of alarms in the forecast replay."""
    replay, _ = store.replay(system, horizon)
    times = replay["e"].to_numpy()
    episodes = store._episodes(times, replay["alarm"].to_numpy(), replay["prob"].to_numpy())
    return [episode["start"] for episode in episodes]


def spread(items: list[int], count: int) -> list[int]:
    """`count` items spread evenly over the list, first and last included."""
    if len(items) <= count:
        return list(items)
    picks = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[index] for index in picks]


def case_row(number: int, moment: int) -> dict | None:
    """The validation row of the predicted incident at `moment`, or None when the agent shows no card."""
    output = recommendation.run(Ctx(SYSTEM, moment, HORIZON), with_first_warning=False)["output"]
    cards = output.get("cards", [])
    if not cards:
        return None
    card = next((item for item in cards if "forecast" in item["sources"]), cards[0])
    lines = card["evidence"]["lines"]
    match = card["playbook"]["match"]
    template = lines[0]["template"] if lines else match.get("template")
    return {"case": number, "system": SYSTEM, "asof": moment, "asof_utc": store._fmt(moment), "horizon_min": HORIZON,
            "forecast_tier": output["forecast"].get("tier"), "forecast_probability": output["forecast"].get("probability"),
            "issue_category": card["category"], "issue_title": card["title"], "issue_component": card["component"],
            "top_log_template": template or "", "matched_entry": card["playbook"]["id"], "match_step": match["step"],
            "similarity": "" if match["similarity"] is None else match["similarity"], "correct_entry": "",
            "reviewer_note": ""}


def main() -> int:
    if VALIDATION_CSV.exists() and "--force" not in sys.argv:
        print(f"{VALIDATION_CSV} exists (it may hold the team's answers); pass --force to rewrite it")
        return 1
    rows = []
    for moment in spread(alarm_run_starts(SYSTEM, HORIZON), CASES):
        row = case_row(len(rows) + 1, moment)
        if row:
            rows.append(row)
    with VALIDATION_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {VALIDATION_CSV}: {len(rows)} predicted incidents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
