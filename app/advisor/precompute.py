"""Precomputed Advisor answers for the demo moments, so the demo does not wait on (or run out of) the language model.

`python -m app.advisor.precompute` asks each demo moment's suggested questions, plus the typed questions of the demo
route, through the normal graph (the model path when a key is set, otherwise the rules) and writes the answers that
passed the checker to app/advisor/precomputed.json. The route serves a stored answer only for the same system,
replay time, horizon and question, with no focus or region start, and marks it `precomputed: true`.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

from app.advisor import model
from app.advisor.eval import RATE_LIMIT_WAIT_S, load_questions, model_error
from app.advisor.graph import ask, suggest

STORE = Path(__file__).with_name("precomputed.json")
SYSTEM = "bgl"
HORIZON = 120
DEMO_MOMENTS = ("warned_1h_before", "warned_after_onset")   # the two moments docs/DEMO.md walks through
TYPED_QUESTIONS = ("Why is CPU high?",)                       # asked by typing in docs/DEMO.md
PAUSE_S = 20             # between questions when a model is configured: Groq's free tier allows a few calls a minute


def key(system: str, asof: int, horizon: int, question: str) -> str:
    """The lookup key: the question is compared case- and space-insensitively."""
    return f"{system}|{int(asof)}|{int(horizon)}|{' '.join(question.lower().split())}"


@lru_cache(maxsize=1)
def stored() -> dict[str, dict]:
    """The precomputed answers by key (empty when the file has not been written)."""
    if not STORE.is_file():
        return {}
    return json.loads(STORE.read_text(encoding="utf-8"))["answers"]


def lookup(system: str, asof: int, horizon: int, question: str) -> dict | None:
    """A copy of the stored answer for this question at this moment, marked as precomputed, or None."""
    answer = stored().get(key(system, asof, horizon, question))
    if answer is None:
        return None
    return {**answer, "precomputed": True}


def demo_questions(asof: int) -> list[str]:
    """The suggested questions at this moment, then the typed ones."""
    suggested = [row["question"] for row in suggest(SYSTEM, asof, HORIZON)["suggestions"]]
    return list(dict.fromkeys([*suggested, *TYPED_QUESTIONS]))


def ask_with_retry(asof: int, question: str) -> dict:
    """One answer; with a model configured, pause first and retry once after a rate limit."""
    if not model.available():
        return ask(SYSTEM, asof, question, HORIZON)
    time.sleep(PAUSE_S)
    answer = ask(SYSTEM, asof, question, HORIZON)
    if "429" in (model_error(answer) or ""):
        time.sleep(RATE_LIMIT_WAIT_S)
        answer = ask(SYSTEM, asof, question, HORIZON)
    return answer


def main() -> None:
    """Answer the demo questions and write the store."""
    moments, _ = load_questions()
    answers, paths = {}, []
    for name in DEMO_MOMENTS:
        asof = moments[name]["asof"]
        for question in demo_questions(asof):
            answer = ask_with_retry(asof, question)
            paths.append(answer["decided_by"])
            if answer["checked"]["passed"]:
                answers[key(SYSTEM, asof, HORIZON, question)] = answer
            print(f"  {name} {answer['decided_by']:5} {answer['checked']['summary']}: {question}")
    STORE.write_text(json.dumps({"moments": list(DEMO_MOMENTS), "answers": answers}, ensure_ascii=False),
                     encoding="utf-8")
    print(f"wrote {len(answers)} answers ({paths.count('model')} by the model) to {STORE}")


if __name__ == "__main__":
    main()
