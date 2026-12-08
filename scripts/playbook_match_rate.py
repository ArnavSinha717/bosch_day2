"""Report how often the matcher chose the playbook entry a person judged correct, from playbook/validation.csv.

    python scripts/playbook_match_rate.py            # compares the entry stored in the file when it was written
    python scripts/playbook_match_rate.py --rerun    # re-runs the Recommendation Agent with the current playbook

Reads the rows whose `correct_entry` column is filled in (an entry id from playbook/playbook.yaml). Prints the
match rate overall and per match step, and lists every disagreement. Rows left empty are counted, not scored.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.recommend.match import PLAYBOOK_DIR, entries  # noqa: E402

VALIDATION_CSV = PLAYBOOK_DIR / "validation.csv"


def read_rows(path: Path) -> list[dict]:
    """Rows of the validation file as dicts keyed by column."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def current_entry(row: dict) -> str:
    """The entry the matcher chooses now for the row's issue (Recommendation Agent at the row's moment)."""
    from app.agents import recommendation
    from app.agents.base import Ctx
    output = recommendation.run(Ctx(row["system"], int(row["asof"]), int(row["horizon_min"])),
                                with_first_warning=False)["output"]
    card = next((item for item in output["cards"] if item["category"] == row["issue_category"]), None)
    return card["playbook"]["id"] if card else ""


def unknown_answers(filled: list[dict]) -> list[str]:
    """Rows whose correct_entry is not an entry id of the playbook."""
    known = {item["id"] for item in entries()}
    return [f"case {row['case']}: '{row['correct_entry']}'" for row in filled if row["correct_entry"] not in known]


def report(filled: list[dict], chosen: dict[str, str]) -> None:
    """Print the overall and per-step match rate and the disagreements."""
    per_step: dict[str, list[bool]] = defaultdict(list)
    for row in filled:
        per_step[row["match_step"]].append(chosen[row["case"]] == row["correct_entry"])
    agreed = sum(sum(results) for results in per_step.values())
    print(f"match rate: {agreed} of {len(filled)} ({agreed / len(filled):.0%})")
    for step, results in sorted(per_step.items()):
        print(f"  matched on {step}: {sum(results)} of {len(results)}")
    for row in filled:
        if chosen[row["case"]] != row["correct_entry"]:
            print(f"  case {row['case']} ({row['issue_title']}, {row['asof_utc']}): matcher {chosen[row['case']]}, "
                  f"person {row['correct_entry']}")


def main() -> int:
    rows = read_rows(VALIDATION_CSV)
    filled = [row for row in rows if row["correct_entry"].strip()]
    print(f"{len(filled)} of {len(rows)} rows have a correct_entry")
    if not filled:
        print("nothing to score yet: fill in correct_entry with a playbook entry id")
        return 0
    unknown = unknown_answers(filled)
    if unknown:
        print("correct_entry is not a playbook entry id in: " + "; ".join(unknown))
        return 1
    rerun = "--rerun" in sys.argv
    chosen = {row["case"]: current_entry(row) if rerun else row["matched_entry"] for row in filled}
    report(filled, chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
