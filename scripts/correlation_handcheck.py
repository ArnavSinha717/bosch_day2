"""Hand-check of the Correlation Agent on five BGL incidents; writes reports/correlation_handcheck.json.

For each warned BGL incident in reports/demo_cases.json, runs the investigation just after the incident ends (the
replay time rounded up to 5 minutes) and records the named root cause, its score and components, the evidence for
and against, and the raw first lines of the root cause and of the labelled incident. The incident's label is read
here only to describe what happened; the agent never sees it.

The judgements are drafts written by reading these outputs. Every one is marked "draft, needs a person". Each draft
names the root cause it was written against; if a later run names a different one, the judgement is marked stale.

    LP2_DATA=bundle python scripts/correlation_handcheck.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import store  # noqa: E402
from app.agents.investigation.graph import investigate  # noqa: E402
from lp2 import common as C  # noqa: E402

FIVE_MIN = 300
STATUS = "draft, needs a person"

# Draft judgements keyed by incident onset (Unix seconds), each with the root-cause id it was written against.
DRAFT_JUDGEMENTS = {
    1132912056: ("network_comm", "Plausible as a description, weak as a cause. The named first line is the same ciod "
                 "socket failure as the labelled incident, in the same second, so the agent names the failure itself "
                 "rather than something before it. Memory errors start in the same minute and precedence on the six "
                 "multi-category midplanes is split 3 to 3: spread decides. Medium is about right."),
    1133457431: ("kernel_system", "Not about the labelled failure. The labelled failure at 17:17 has 25 lines and does "
                 "not form a significant incident, so the agent investigated the larger kernel incident that ended 30 "
                 "min earlier. Within that incident kernel messages clearly came first (34 of 35 midplanes), but its "
                 "first line is an INFO-level interrupt summary, so calling the category 'errors' overstates it. High "
                 "confidence here is about initiator order, not about the 17:17 failure."),
    1132853786: ("memory_error", "Plausible. The named first line, a fatal machine-check (cache parity) interrupt on "
                 "R03-M1, is the labelled incident's own first line, and memory errors came first on 12 of 21 "
                 "multi-category midplanes. But 9 of 21 disagree and three earlier-incident candidates score within "
                 "0.06, so Medium is generous. A person should check whether the network incidents between 16:47 and "
                 "17:26 are related."),
    1132604435: ("memory_error@G40344", "Doubtful. The named first line is a corrected DDR error (INFO) on one midplane "
                 "two hours earlier: the initiator of an earlier network incident on 128 midplanes that shares all 66 "
                 "midplanes with the timeouts. A link between that network incident and the timeouts is plausible; "
                 "naming corrected memory errors on 5 midplanes as the root cause of application timeouts is not. "
                 "This shows how an earlier-incident candidate can outrank the main incident's own categories."),
    1127264480: ("job_scheduler", "Plausible. A job-load failure ('invalid or missing program image') reached 126 "
                 "midplanes six minutes before the labelled kernel terminations and came first on every multi-category "
                 "midplane; a failed job load followed by kernel termination is a coherent chain. A person should "
                 "confirm that the 'kernel terminated' lines belong to the same job."),
}


def utc(t: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t))


def raw_text(line_no: int | None) -> str | None:
    """The raw log line, for the record (it is never given to a language model)."""
    if line_no is None:
        return None
    row = store.raw_line("bgl", int(line_no), False)
    return row.get("text") if isinstance(row, dict) else None


def judgement_for(onset: int, root_cause_id: str | None) -> dict:
    draft = DRAFT_JUDGEMENTS.get(onset)
    if draft is None:
        return {"status": STATUS, "text": "No draft yet."}
    judged_id, text = draft
    if judged_id != root_cause_id:
        return {"status": f"stale: written for {judged_id}, the agent now names {root_cause_id}", "text": text}
    return {"status": STATUS, "text": text}


def check_case(case: dict) -> dict:
    incident = case["incident"]
    replay_time = -(-incident["end"] // FIVE_MIN) * FIVE_MIN
    report = investigate("bgl", replay_time)["report"]
    root_cause = report["root_cause"]
    main = report["incident"]
    return {
        "labelled_incident": {"label": incident["label"], "onset": incident["onset"], "end": incident["end"],
                              "onset_utc": utc(incident["onset"]), "lines": incident["lines"],
                              "first_line": incident["first_line_no"],
                              "first_line_text": raw_text(incident["first_line_no"])},
        "replay_time": replay_time,
        "main_incident": main and {k: main[k] for k in ("title", "start", "end", "nodes", "lines", "consequences")},
        "named_root_cause": root_cause and {
            "id": root_cause["id"], "name": root_cause["name"], "confidence": root_cause["confidence"],
            "score": root_cause["score"], "components": root_cause["components"],
            "first_entity": root_cause["first_entity"], "first_seen_utc": utc(root_cause["first_seen"]),
            "first_line": root_cause["first_line"], "first_line_text": raw_text(root_cause["first_line"]),
            "from_earlier_incident": root_cause["precursor_incident"]},
        "alternatives": [{"id": a["id"], "name": a["name"], "score": a["score"]} for a in report["alternatives"][:4]],
        "evidence_for": [item["text"] for item in report["supporting"]],
        "evidence_against": [item["text"] for item in report["contradicting"]],
        "investigation_steps": report["investigation"]["steps"],
        "judgement": judgement_for(incident["onset"], root_cause and root_cause["id"]),
    }


def main() -> None:
    cases = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    warned = [c for c in cases if c["kind"] == "warned" and c.get("incident")][:5]
    out = {"what": "Hand-check of the Correlation Agent on five BGL incidents from reports/demo_cases.json "
                   "(the warned cases), run just after each incident ends.",
           "status": STATUS,
           "how_to_review": "For each case, read the named root cause, its first raw line and the evidence for and "
                            "against, then replace the draft judgement and set status to reviewed.",
           "cases": [check_case(c) for c in warned]}
    path = C.REPORTS / "correlation_handcheck.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for case in out["cases"]:
        rc = case["named_root_cause"]
        print(case["labelled_incident"]["onset_utc"], rc and (rc["id"], rc["confidence"]), case["judgement"]["status"])
    print("wrote", path)


if __name__ == "__main__":
    main()
