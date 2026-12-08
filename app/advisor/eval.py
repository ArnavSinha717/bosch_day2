"""Evaluate the Advisor on the fixed question set in eval_questions.yaml and write reports/advisor_eval.json.

Each question is answered at its replay moment by the rules path and, when a model key is set, by the model path.
Per answer it records the routed intent against the hand label, whether the checker passed and how many claims were
backed, whether the required evidence was cited, any citation dated after the replay time, which path answered and
the time taken. Reads the case files and passages; returns nothing, writes one JSON report.

    python -m app.advisor.eval                 # rules path, plus the model path when a key is set
    python -m app.advisor.eval --rules-only
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

import yaml

from app.advisor import model
from app.advisor.graph import ask
from lp2 import common as C

QUESTIONS = Path(__file__).with_name("eval_questions.yaml")
OUT = C.REPORTS / "advisor_eval.json"
SYSTEM = "bgl"
PAUSE_S = 20             # between model questions: Groq's free tier allows a few thousand tokens a minute
RATE_LIMIT_WAIT_S = 65   # after an HTTP 429, wait out the one-minute window before the single retry


def load_questions() -> tuple[dict, list[dict]]:
    """The moments and the questions, each question with its moment's replay time."""
    spec = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    moments = spec["moments"]
    questions = [{**q, "asof": moments[q["moment"]]["asof"], "must_cite": q.get("must_cite", [])}
                 for q in spec["questions"]]
    return moments, questions


@contextlib.contextmanager
def rules_only() -> Iterator[None]:
    """Answer through the rules path even when a model key is set."""
    available = model.available
    model.available = lambda: False
    try:
        yield
    finally:
        model.available = available


def score(question: dict, answer: dict) -> dict:
    """One evaluation row: what was expected, what came back, and whether each check held."""
    cited = set(answer["cited"])
    after = [item_id for item_id, item in answer["evidence"].items()
             if item.get("time") is not None and item["time"] > question["asof"]]
    return {"id": question["id"], "moment": question["moment"], "question": question["question"],
            "expected_intent": question["intent"], "intent": answer["intent"],
            "route_ok": answer["intent"] == question["intent"], "route_by": answer["route_by"],
            "decided_by": answer["decided_by"], "model_attempts": answer["model_attempts"],
            "passed": answer["checked"]["passed"], "claims": answer["checked"]["claims"],
            "backed": answer["checked"]["backed"], "missing_cites": sorted(set(question["must_cite"]) - cited),
            "cited_after_asof": after, "model_error": model_error(answer), "ms": answer["ms"],
            "answer": answer["answer"]}


def model_error(answer: dict) -> str | None:
    """The short reason the model was not used, from the compose step of the trace, if any."""
    for step in answer["trace"]:
        if step["step"] == "compose" and "model failed:" in step["result"]:
            return step["result"].split("model failed:", 1)[1].split(")", 1)[0].strip()
    return None


def run_rules(questions: list[dict]) -> list[dict]:
    """Every question through the rules path."""
    with rules_only():
        return [score(q, ask(SYSTEM, q["asof"], q["question"])) for q in questions]


def run_model(questions: list[dict], pause_s: float) -> list[dict]:
    """Every question through the model path, pausing between questions and retrying once after a rate limit."""
    rows = []
    for number, question in enumerate(questions):
        if number:
            time.sleep(pause_s)
        row = score(question, ask(SYSTEM, question["asof"], question["question"]))
        if row["model_error"] and "429" in row["model_error"]:
            time.sleep(RATE_LIMIT_WAIT_S)
            row = score(question, ask(SYSTEM, question["asof"], question["question"]))
        rows.append(row)
        print(f"  {row['id']} {row['decided_by']:5} attempts={row['model_attempts']} passed={row['passed']}")
    return rows


def summarise(rows: list[dict]) -> dict:
    """Rates over the rows of one path."""
    count = len(rows)
    times = sorted(row["ms"] for row in rows)
    required = [row for row in rows if row["expected_intent"] != "out_of_scope"]
    return {"questions": count,
            "route_accuracy": round(sum(row["route_ok"] for row in rows) / count, 3),
            "checker_passed": round(sum(row["passed"] for row in rows) / count, 3),
            "claims_backed": f"{sum(row['backed'] for row in rows)} of {sum(row['claims'] for row in rows)}",
            "required_citations_present": round(sum(not row["missing_cites"] for row in required) / len(required), 3),
            "answers_citing_after_asof": sum(bool(row["cited_after_asof"]) for row in rows),
            "answered_by_model": sum(row["decided_by"] == "model" for row in rows),
            "model_first_draft_passed": sum(row["decided_by"] == "model" and row["model_attempts"] == 1
                                            for row in rows),
            "model_errors": sum(bool(row["model_error"]) for row in rows),
            "median_ms": statistics.median(times), "max_ms": times[-1]}


def model_section(questions: list[dict], pause_s: float) -> dict:
    """The model path's results, or why it was skipped."""
    if not model.available():
        return {"skipped": "no language-model key set (GROQ_API_KEY or GEMINI_API_KEY)"}
    from app import llm
    # provider() and model() are in the shared client but not in the interface every client must offer
    provider = getattr(llm, "provider", lambda: None)()
    model_name = getattr(llm, "model", lambda: None)()
    rows = run_model(questions, pause_s)
    return {"provider": provider, "model": model_name, "summary": summarise(rows), "rows": rows}


def main() -> None:
    """Run the evaluation and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rules-only", action="store_true", help="skip the model path even when a key is set")
    parser.add_argument("--pause", type=float, default=PAUSE_S, help="seconds between model questions")
    args = parser.parse_args()
    moments, questions = load_questions()
    for asof in {m["asof"] for m in moments.values()}:      # build each case file once, outside the timings
        with rules_only():
            ask(SYSTEM, asof, "What's with your logs?")
    rules = run_rules(questions)
    report = {"system": SYSTEM, "questions_file": "app/advisor/eval_questions.yaml", "moments": moments,
              "rules": {"summary": summarise(rules), "rows": rules},
              "model": {"skipped": "--rules-only"} if args.rules_only else model_section(questions, args.pause)}
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rules": report["rules"]["summary"],
                      "model": report["model"].get("summary", report["model"])}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
