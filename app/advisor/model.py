"""The language-model path of `route` and `compose`, through the project's shared client (app/llm.py).

The model receives only the evidence package: each item's ID, title and sentences, and the retrieved passages.
Quoted message templates are masked and no raw log line is ever included; only counts, event types, times, IDs and
line references reach the prompt. The model returns JSON; this module turns it into a route or a draft, and the
checker decides whether a draft is shown. Every call goes through a small cache keyed by question, case and focus.
Any failure raises ModelFailed, and the caller falls back to the rules.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict

from app import llm
from app.advisor import intents

TIMEOUT_S = 15             # one slow call must not hold a question for long; the rules answer instead
CACHE_SIZE = 256           # answers for a demo's worth of (question, moment, focus) combinations
QUOTED_TEMPLATE = re.compile(r"[\"“]([^\"”]{12,})[\"”]")   # a message template quoted inside a Skeptic note

ROUTE_PROMPT = """You route an operator's question about a log-monitoring dashboard to one intent.
Intents: summary (overall state), is_normal (is an anomaly or spike normal, why was it rejected), why (why did the
incident happen, why is the risk what it is), what_next (what happens next, how long, forecast), what_to_do (what
should the operator do), seen_before (has this happened before), how_sure (how reliable, what would change the
conclusion), out_of_scope (CPU, memory use, latency or other readings the logs do not contain, or a request to
execute an action).
Also pick the evidence ID the question is about from the list given, or null.
Reply with JSON only: {"intent": "...", "target": "<ID or null>"}"""

COMPOSE_PROMPT = """You are the Advisor of a log-monitoring dashboard. Answer the operator's question using ONLY the
evidence given. Rules:
- Two to five sentences. Each sentence lists the evidence IDs it rests on in "cite".
- Copy every number, time and node name exactly as it appears in the evidence that sentence cites. Never compute,
  round differently or invent a number, time, node or line number.
- Never state anything dated after the replay time, except a forecast window, which you call a forecast.
- When you quote a passage marked "measured in evaluation", the sentence must say "Measured in evaluation".
- "actions" may only repeat, word for word, actions listed on a recommendation card (kind "card"); otherwise [].
- The root cause (RC) is an association in time and place, not proven cause: call it the likely cause; never write
  that something "was caused by" it.
- LogPulse only reads and recommends; never say it will execute, restart or change anything.
- The logs contain no CPU, memory-use, latency or version readings; say so if asked.
Reply with JSON only:
{"sentences": [{"text": "...", "cite": ["ID", ...]}], "actions": [{"text": "...", "card": "C1"}]}"""


class ModelFailed(Exception):
    """The model is unavailable, or its reply could not be used."""


class _Cache:
    """A small thread-safe LRU cache of model replies."""

    def __init__(self, size: int):
        self.size = size
        self.rows: OrderedDict = OrderedDict()
        self.lock = threading.Lock()      # the server answers requests on several threads

    def get(self, key: tuple) -> dict | None:
        """The cached reply, marked as recently used; None when absent."""
        with self.lock:
            if key in self.rows:
                self.rows.move_to_end(key)
            return self.rows.get(key)

    def put(self, key: tuple, value: dict) -> None:
        """Store a reply, dropping the least recently used when full."""
        with self.lock:
            self.rows[key] = value
            while len(self.rows) > self.size:
                self.rows.popitem(last=False)


_cache = _Cache(CACHE_SIZE)


def available() -> bool:
    """Whether a language model can be asked."""
    return llm.available()


def case_key(case: dict) -> tuple:
    """The part of a cache key that names the moment: system, replay time, horizon and region start."""
    context = case["context"]
    return context["system"], context["asof"], context["horizon"], context["start"]


# ------------------------------------------------------------------ route
def route(question: str, focus: str | None, case: dict) -> dict:
    """The model's intent and target, validated against the intents and the case file's IDs."""
    subjects = [item_id for item_id in case["items"] if not item_id.startswith("L:")]   # raw lines are never subjects
    listing = "\n".join(f"{item_id}: {case['items'][item_id]['title']}" for item_id in subjects)
    request = f"Evidence IDs:\n{listing}\n\nFocus: {focus or 'none'}\nQuestion: {question}"
    messages = [{"role": "system", "content": ROUTE_PROMPT}, {"role": "user", "content": request}]
    reply = _ask_json(("route", question, case_key(case), focus), messages)
    intent, target = reply.get("intent"), reply.get("target")
    if intent not in intents.INTENTS:
        raise ModelFailed(f"unknown intent {intent!r}")
    if target not in case["items"]:         # an invented or missing target: the rules pick one for this intent
        target = intents.pick_target(intent, question, focus, case)
    return {"intent": intent, "target": target, "variant": intents.out_of_scope_variant(intent, question),
            "reason": "the language model", "rule": "", "decided_by": "model"}


# ------------------------------------------------------------------ compose
def compose(question: str, decided: dict, case: dict, evidence: dict[str, dict], failures: list[str]) -> dict:
    """A draft written by the model from the evidence package; `failures` are the checker's notes on the last try."""
    package = evidence_package(case, evidence)
    retry = ""
    if failures:
        retry = "\n\nYour previous answer failed these checks; fix them:\n- " + "\n- ".join(failures)
    about = decided["target"] or "the whole case"
    request = (f"Replay time: {case['context']['asof']} (epoch seconds, UTC)\n"
               f"Intent: {decided['intent']}; about: {about}\n"
               f"Question: {question}\n\nEvidence:\n{package}{retry}")
    messages = [{"role": "system", "content": COMPOSE_PROMPT}, {"role": "user", "content": request}]
    key = ("compose", question, case_key(case), decided.get("target"), tuple(failures))
    reply = _ask_json(key, messages)
    return draft_from_reply(reply, evidence)


def evidence_package(case: dict, evidence: dict[str, dict]) -> str:
    """Every citable item as 'ID (kind): title. sentences', with quoted message templates masked."""
    lines = []
    for item_id, item in evidence.items():
        label = " [measured in evaluation]" if item["facts"].get("measured") else ""
        body = " ".join([item["text"], *item["details"]])
        lines.append(f"{item_id} ({item['kind']}){label}: {item['title']}. {mask_templates(body)}")
        if item["kind"] == "card":
            lines.append(f"{item_id} actions: " + json.dumps(item["facts"]["actions"]))
    return "\n".join(lines)


def mask_templates(text: str) -> str:
    """Replace quoted message templates with a placeholder: no log text goes into a prompt."""
    return QUOTED_TEMPLATE.sub('"<message type>"', text)


def draft_from_reply(reply: dict, evidence: dict[str, dict]) -> dict:
    """The draft shape from the model's JSON, or ModelFailed when it does not have that shape. The next step is
    left to the template, because the checker does not read it."""
    sentences = reply.get("sentences")
    if not isinstance(sentences, list) or not sentences:
        raise ModelFailed("reply has no sentences")
    cleaned = []
    for sentence in sentences:
        if not isinstance(sentence, dict) or not isinstance(sentence.get("text"), str):
            raise ModelFailed("a sentence is not {text, cite}")
        cite = sentence.get("cite") or []
        cleaned.append({"text": sentence["text"].strip(), "cite": [str(c) for c in cite if c]})
    actions = [a for a in reply.get("actions") or [] if isinstance(a, dict) and isinstance(a.get("text"), str)]
    return {"sentences": cleaned, "actions": [with_approval(a, evidence) for a in actions], "next_step": None}


def with_approval(action: dict, evidence: dict[str, dict]) -> dict:
    """The action with its card's approval flag; an action that is on no card is kept as is for the checker to fail."""
    for item_id, item in evidence.items():
        if item["kind"] == "card" and action["text"] in item["facts"]["actions"]:
            approval = item["facts"]["needs_approval"][item["facts"]["actions"].index(action["text"])]
            return {"text": action["text"], "needs_approval": approval, "card": item_id}
    return {"text": action["text"], "needs_approval": True, "card": str(action.get("card") or "")}


def short_reason(error: Exception) -> str:
    """The client's error up to its first colon: the provider's reply body can name the account, and the trace
    is shown in the browser."""
    return str(error).split(":", 1)[0]


def _ask_json(key: tuple, messages: list[dict]) -> dict:
    """One cached JSON call to the shared client."""
    cached = _cache.get(key)
    if cached is not None:
        return cached
    try:
        reply = llm.complete(messages, want_json=True, timeout_s=TIMEOUT_S)
    except llm.LLMUnavailable as error:
        raise ModelFailed(short_reason(error)) from None
    try:
        parsed = json.loads(reply["text"])
    except (json.JSONDecodeError, TypeError, KeyError):
        raise ModelFailed("reply is not JSON") from None
    if not isinstance(parsed, dict):
        raise ModelFailed("reply is not a JSON object")
    _cache.put(key, parsed)
    return parsed
