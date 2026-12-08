"""The Advisor's question-answering flow: a LangGraph graph, separate from the batch pipeline.

    START -> route -> gather -> retrieve -> compose -> verify -> END
                                               ^          |
                                               +- once ---+   then the template fallback

route     picks the intent and its target item: keyword rules, then the model when one is configured
gather    calls the tools that intent needs (tools.py)
retrieve  fetches reference passages: a BM25 search plus the passages the intent always needs (index.py)
compose   writes the answer: the language model when one is configured (model.py), else the template
          (templates.py)
verify    the checker (checker.py). A failed model answer is composed again once, with the list of failures;
          after a second failure, or when the rules wrote it, the fallback keeps the template sentences that pass.

`ask(...)` runs the graph and returns the answer shape: answer, sentences, cited, evidence, next_step, actions,
confidence, limits, suggestions, decided_by, checked and trace. The server keeps no conversation state.
"""
from __future__ import annotations

import operator
import time
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app import store
from app.advisor import checker, index, intents, model, tools
from app.advisor.evidence import CONFIDENCE_RANK
from app.advisor.suggest import suggestions
from app.advisor.templates import Composer, first_sentences
from app.agents.base import Run

MAX_QUESTION_CHARS = 300      # the brief's cap on a question; the route rejects longer ones before they get here
MAX_MODEL_ATTEMPTS = 2        # the brief: compose again once with the failures, then fall back to the template

# What each intent searches for (collections and extra query words) and the passages it always needs.
RETRIEVAL = {
    "summary": ([], ""),
    "is_normal": (["glossary"], "skeptic verdict normal spike daily rhythm"),
    "why": (["glossary"], "event type"),
    "what_next": (["system_facts"], "forecast horizon time to incident estimate"),
    "what_to_do": (["playbook"], "action"),
    "seen_before": (["past_incidents"], "incident"),
    "how_sure": (["system_facts"], "measured confidence forecast recall false alarms BGL"),
    "out_of_scope": (["system_facts"], "logs do not contain never executes"),
}
# Passages an intent's template quotes whatever the search finds (by ID, or by section title, which survives edits
# above the section that would renumber its ID).
PINNED = {"is_normal": ["G:skeptic"], "what_next": ["D:limits#3"], "what_to_do": ["D:limits#2"],
          "out_of_scope": ["D:limits#1", "D:limits#2"]}
PINNED_TITLES = {"how_sure": ["PREDICTION.md: Known weaknesses"]}
# IDs an intent's answer must cite when the case file holds them: "What's with your logs?" must name the top card.
REQUIRED = {"summary": ("C1",)}
# The limits shown under each kind of answer (the answer's "limits" field).
LIMIT_PASSAGES = {"summary": ["D:limits#6"], "is_normal": ["D:limits#6"], "what_next": ["D:limits#3", "D:limits#5"],
                  "what_to_do": ["D:limits#2"], "seen_before": ["D:limits#6"],
                  "out_of_scope": ["D:limits#1", "D:limits#2"]}


class AdvisorState(TypedDict, total=False):
    """What the nodes pass along: each node returns only the keys it changes."""
    question: str
    focus: str | None
    ctx: dict                 # system, asof, horizon, start
    case: dict                # the case file (casefile.py)
    route: dict               # intent, target, variant, reason, decided_by
    evidence: dict            # every citable item by ID: case file, tool results, passages
    draft: dict               # sentences, actions, next_step
    check: dict               # the checker's result on the draft
    attempts: int             # model compose attempts so far
    decided_by: str           # "rules" or "model": who wrote the draft
    trace: Annotated[list, operator.add]   # appended to by every node


# ------------------------------------------------------------------ nodes
def route_node(state: AdvisorState) -> dict:
    """Read the case file, then pick the intent and its target."""
    started = time.perf_counter()
    ctx = state["ctx"]
    run = Run("advisor")
    case = run.call("get_case", tools.get_case, ctx["system"], ctx["asof"], ctx["horizon"], ctx["start"],
                    summary=lambda c: f"{len(c['items'])} evidence items")
    focus = intents.resolve_focus(state.get("focus"), case)
    decided = route_question(state["question"], focus, case)
    about = decided["target"] or "the whole case"
    step = _step("route", f"{decided['intent']} ({decided['reason']}), about {about}", started)
    return {"case": case, "route": decided, "evidence": dict(case["items"]), "trace": _tagged(run, "route") + [step]}


def route_question(question: str, focus: str | None, case: dict) -> dict:
    """Rules first; the model routes only a question that no keyword rule or focus decided (a matched rule is never
    overruled: in a live test the model sent "What's with your logs?" to out_of_scope)."""
    decided = intents.route(question, focus, case)
    if decided["reason"] != intents.NO_RULE_REASON or not model.available():
        return decided
    try:
        return model.route(question, focus, case)
    except model.ModelFailed as error:
        return {**decided, "reason": f"{decided['reason']} (model route failed: {error})"}


def gather_node(state: AdvisorState) -> dict:
    """Call the tools the intent needs; their results become citable items."""
    started = time.perf_counter()
    ctx, case, decided = state["ctx"], state["case"], state["route"]
    run = Run("advisor")
    found = {}
    if decided["intent"] == "is_normal":
        found = _gather_comparison(run, ctx, case, decided["target"])
    elif decided["intent"] == "why" and decided["target"] == "RC":
        found = _gather_log_search(run, ctx, case)
    elif decided["intent"] == "seen_before":
        found = _gather_history(run, ctx, case)
    step = _step("gather", ", ".join(found) or "no tool needed", started)
    return {"evidence": {**state["evidence"], **found}, "trace": _tagged(run, "gather") + [step]}


def _gather_comparison(run: Run, ctx: dict, case: dict, target: str | None) -> dict:
    """CMP: the anomaly's peak bin (or the replay time) against the daily rhythm."""
    moment = case["items"][target]["facts"]["peak_t"] if target in case["items"] else ctx["asof"]
    result = run.call("compare_to_normal", tools.compare_to_normal, ctx["system"], moment, ctx["asof"],
                      summary=lambda r: f"{r['lines']} lines, {r['error_lines']} error-like")
    return {"CMP": tools.comparison_item(result, ctx["asof"])} if result else {}


def _gather_log_search(run: Run, ctx: dict, case: dict) -> dict:
    """LOG: the root cause's event type on its first node, over the window."""
    root = case["items"].get("RC", {}).get("facts", {})
    if not root.get("named"):
        return {}
    lo = case["context"]["window"][0]
    result = run.call("search_logs", tools.search_logs, ctx["system"], root["first_entity"], root["category"], lo,
                      ctx["asof"], ctx["asof"], summary=lambda r: f"{r['lines']} lines in {r['runs']} runs")
    return {"LOG": tools.log_item(result, ctx["asof"])} if result else {}


def _gather_history(run: Run, ctx: dict, case: dict) -> dict:
    """SIM and the passages of the latest similar incidents that ended before this one began."""
    category = _subject_category(case)
    if not category:
        return {}
    incident = case["items"].get("I1", {}).get("facts", {})
    before = min(int(incident.get("start", ctx["asof"])), ctx["asof"])    # this incident is not an earlier one
    result = run.call("similar_incidents", tools.similar_incidents, ctx["system"], category, before,
                      summary=lambda r: f"{r['count']} earlier incidents")
    if not result:
        return {}
    found = {"SIM": tools.similar_item(result, before)}
    for row in result["latest"]:
        passage = index.by_id(row["passage"])
        if passage and index.visible(passage, ctx["asof"]):
            found[passage["id"]] = tools.passage_item(passage)
    return found


def _subject_category(case: dict) -> str | None:
    """The event type a question about 'this' refers to: the root cause, else the main incident's."""
    items = case["items"]
    if items.get("RC", {}).get("facts", {}).get("named"):
        return items["RC"]["facts"]["category"]
    return items.get("I1", {}).get("facts", {}).get("category")


def retrieve_node(state: AdvisorState) -> dict:
    """Search the collections the intent needs, and add the passages it always cites."""
    started = time.perf_counter()
    ctx, case, decided = state["ctx"], state["case"], state["route"]
    collections, hint = RETRIEVAL[decided["intent"]]
    run = Run("advisor")
    found = {}
    if collections:
        query = " ".join([state["question"], hint, _subject_words(case)])
        rows = run.call("retrieve", tools.retrieve, query, collections, ctx["asof"],
                        summary=lambda r: ", ".join(p["id"] for p in r) or "no passage above the floor") or []
        found.update({row["id"]: tools.passage_item(row) for row in rows})
    for passage_id in _pinned(decided, case):
        passage = index.by_id(passage_id)
        if passage and index.visible(passage, ctx["asof"]):
            found[passage_id] = tools.passage_item(passage)
    step = _step("retrieve", ", ".join(found) or "no passage", started)
    return {"evidence": {**state["evidence"], **found}, "trace": _tagged(run, "retrieve") + [step]}


def _subject_words(case: dict) -> str:
    """The subject's event type in words, added to the search query."""
    category = _subject_category(case)
    return store.SHORT_CAT.get(category, "") if category else ""


def _pinned(decided: dict, case: dict) -> list[str]:
    """IDs of the passages this intent always cites."""
    pinned = list(PINNED.get(decided["intent"], []))
    titled = [index.by_title(title) for title in PINNED_TITLES.get(decided["intent"], [])]
    pinned += [row["id"] for row in titled if row]
    category = _subject_category(case)
    if decided["intent"] == "why" and category:
        pinned.append(f"G:{category}")
    card = case["items"].get(decided.get("target") or "", {})
    if decided["intent"] == "what_to_do" and card.get("kind") == "card":
        pinned.append(f"P:{card['facts']['playbook']}")
    return pinned


def compose_node(state: AdvisorState) -> dict:
    """Write the answer: the language model when available (given the last check's failures), else the template."""
    started = time.perf_counter()
    attempts = state.get("attempts", 0)
    composer = Composer(state["route"], state["case"], state["evidence"])
    note = _why_not_the_model(state["route"]["intent"], attempts)
    if note is None:
        failures = state["check"]["failures"] if state.get("decided_by") == "model" else []
        try:
            draft = model.compose(state["question"], state["route"], state["case"], state["evidence"], failures)
            draft["next_step"] = composer.draft()["next_step"]     # the checker does not read it: keep the template's
            step = _step("compose", f"model, attempt {attempts + 1}, {len(draft['sentences'])} sentences", started)
            return {"draft": draft, "attempts": attempts + 1, "decided_by": "model", "trace": [step]}
        except model.ModelFailed as error:
            note = f"model failed: {error}"
    draft = composer.draft()
    step = _step("compose", f"template for {state['route']['intent']} ({note}), "
                            f"{len(draft['sentences'])} sentences", started)
    return {"draft": draft, "decided_by": "rules", "trace": [step]}


def _why_not_the_model(intent: str, attempts: int) -> str | None:
    """Why the template writes this answer, or None when the model should try."""
    if intent == "out_of_scope":
        return "fixed answer"           # the brief: out of scope gets a fixed honest answer, never the model's
    if not model.available():
        return "no model configured"
    if attempts >= MAX_MODEL_ATTEMPTS:
        return "model attempts used up"
    return None


def verify_node(state: AdvisorState) -> dict:
    """Run the checker on the draft."""
    started = time.perf_counter()
    result = checker.check(state["draft"], state["evidence"], state["ctx"]["asof"], required_ids(state))
    summary = result["summary"] + ("" if result["passed"] else f"; {len(result['failures'])} failure(s)")
    return {"check": result, "trace": [_step("verify", summary, started)]}


def fallback_node(state: AdvisorState) -> dict:
    """The template answer, keeping only the sentences and actions that pass the checker."""
    started = time.perf_counter()
    draft = Composer(state["route"], state["case"], state["evidence"]).draft()
    draft["next_step"] = draft["next_step"] or state["draft"].get("next_step")
    asof, evidence = state["ctx"]["asof"], state["evidence"]
    draft["sentences"] = [s for s in draft["sentences"] if not checker.sentence_problems(s, evidence, asof)]
    draft["actions"] = [a for a in draft["actions"] if not checker.action_problem(a, evidence)]
    result = checker.check(draft, evidence, asof, required_ids(state))
    step = _step("fallback", f"template kept {len(draft['sentences'])} sentences; {result['summary']}", started)
    return {"draft": draft, "check": result, "decided_by": "rules", "trace": [step]}


def required_ids(state: AdvisorState) -> tuple[str, ...]:
    """The IDs this answer must cite: the intent's required IDs that are in the evidence."""
    wanted = REQUIRED.get(state["route"]["intent"], ())
    return tuple(item_id for item_id in wanted if item_id in state["evidence"])


def after_verify(state: AdvisorState) -> str:
    """Done when the check passes; a failed model answer gets one more try, unless it left out a required ID;
    otherwise the template fallback."""
    if state["check"]["passed"]:
        return "done"
    if state["check"]["missing_required"]:      # the template always cites them: use it rather than retry
        return "fallback"
    if state.get("decided_by") == "model" and state.get("attempts", 0) < MAX_MODEL_ATTEMPTS:
        return "compose"
    return "fallback"


@lru_cache(maxsize=1)
def graph() -> CompiledStateGraph:
    """The compiled Advisor graph."""
    builder = StateGraph(AdvisorState)
    for name, node in (("route", route_node), ("gather", gather_node), ("retrieve", retrieve_node),
                       ("compose", compose_node), ("verify", verify_node), ("fallback", fallback_node)):
        builder.add_node(name, node)
    builder.add_edge(START, "route")
    builder.add_edge("route", "gather")
    builder.add_edge("gather", "retrieve")
    builder.add_edge("retrieve", "compose")
    builder.add_edge("compose", "verify")
    builder.add_conditional_edges("verify", after_verify, {"done": END, "compose": "compose", "fallback": "fallback"})
    builder.add_edge("fallback", END)
    return builder.compile()


# ------------------------------------------------------------------ entry points
def ask(system: str, asof: int, question: str, horizon: int = 120, start: int | None = None,
        focus: str | None = None) -> dict:
    """Answer one question at one replay moment."""
    started = time.perf_counter()
    question = " ".join(question.split())[:MAX_QUESTION_CHARS]
    ctx = {"system": system, "asof": int(asof), "horizon": int(horizon), "start": start}
    state = graph().invoke({"question": question, "focus": focus or None, "ctx": ctx, "attempts": 0, "trace": []})
    answer = answer_from_state(state)
    answer["ms"] = round((time.perf_counter() - started) * 1000, 1)
    return answer


def suggest(system: str, asof: int, horizon: int = 120, start: int | None = None) -> dict:
    """Suggested questions for this replay moment."""
    case = tools.get_case(system, int(asof), int(horizon), start)
    return {"system": system, "asof": int(asof), "suggestions": suggestions(case)}


def answer_from_state(state: AdvisorState) -> dict:
    """The answer shape the API returns."""
    draft, evidence, decided = state["draft"], state["evidence"], state["route"]
    cited = list(dict.fromkeys(item_id for s in draft["sentences"] for item_id in s["cite"]))
    shown = {item_id: _public(evidence[item_id]) for item_id in cited if item_id in evidence}
    for item_id in _line_refs(draft, evidence):
        shown.setdefault(item_id, _public(evidence[item_id]))
    return {"question": state["question"], "intent": decided["intent"], "target": decided["target"],
            "answer": " ".join(_render(s) for s in draft["sentences"]), "sentences": draft["sentences"],
            "cited": cited, "evidence": shown, "next_step": draft["next_step"], "actions": draft["actions"],
            "confidence": weakest_link([evidence[i] for i in cited if i in evidence]),
            "limits": _limits(decided["intent"], state["case"]),
            "suggestions": suggestions(state["case"], asked_intent=decided["intent"]),
            "decided_by": state["decided_by"], "route_by": decided["decided_by"],
            "model_attempts": state.get("attempts", 0), "checked": state["check"],
            "trace": state["trace"], "asof": state["ctx"]["asof"], "system": state["ctx"]["system"]}


def weakest_link(items: list[dict]) -> dict:
    """The lowest confidence among the cited items: an answer never claims more certainty than its sources."""
    rated = [item for item in items if item.get("confidence")]
    if not rated:
        return {"level": "Not rated", "weakest": None, "text": "None of the cited items carries a confidence."}
    weakest = min(rated, key=lambda item: CONFIDENCE_RANK[item["confidence"]["level"]])
    level = weakest["confidence"]["level"]
    return {"level": level, "weakest": weakest["id"],
            "text": f"{level}: the weakest cited source is {weakest['id']} ({weakest['confidence']['source']})."}


def _limits(intent: str, case: dict) -> list[str]:
    """The known limits that bear on this kind of answer."""
    rows = [index.by_id(passage_id) for passage_id in LIMIT_PASSAGES.get(intent, [])]
    out = [first_sentences(row["text"]) for row in rows if row]
    if intent in ("why", "how_sure", "summary"):     # the answers that lean on the investigation's conclusion
        out += case["limits"][:3]
    return list(dict.fromkeys(out))


def _line_refs(draft: dict, evidence: dict) -> list[str]:
    """Raw-line references written inside the sentences (for example 'L:4282423'), when they are known items."""
    refs = [ref for s in draft["sentences"] for ref in checker.LINE_REF.findall(s["text"])]
    return [ref for ref in dict.fromkeys(refs) if ref in evidence]


def _render(sentence: dict) -> str:
    """The sentence with its citations before the full stop: 'It began at 09:47 [I1].'"""
    cites = f" [{', '.join(sentence['cite'])}]" if sentence["cite"] else ""
    text = sentence["text"].rstrip()
    if text.endswith("."):
        return f"{text[:-1]}{cites}."
    return f"{text}{cites}"


def _public(item: dict) -> dict:
    """The fields of an evidence item the browser needs to show and open it."""
    return {key: item[key] for key in ("id", "kind", "title", "text", "link", "time")}


def _step(node: str, result: str, started: float) -> dict:
    """One graph step in the trace, with its wall time."""
    ms = round((time.perf_counter() - started) * 1000, 1)
    return {"step": node, "agent": "advisor", "tool": None, "args": {}, "ms": ms, "status": "ok", "result": result}


def _tagged(run: Run, node: str) -> list[dict]:
    """The tool calls a node made, labelled with the node."""
    return [{**row, "step": node} for row in run.trace]
