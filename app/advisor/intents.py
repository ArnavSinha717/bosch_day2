"""Routing: which of the eight intents a question asks, and which case-file item it is about.

Reads the question, an optional focus ID (sent by a follow-up or an "ask why" button) and the case file. Returns
the intent, its target item and the rule that decided. Keyword rules only (the model's route, for questions no
rule matches, is in model.py); the first rule that matches wins.
"""
from __future__ import annotations

import re

INTENTS = ("summary", "is_normal", "why", "what_next", "what_to_do", "seen_before", "how_sure", "out_of_scope")

# Readings the logs do not contain, and commands the Advisor will not carry out.
METRICS = (r"\b(cpu|processor load|load average|ram|heap|memory (usage|use|utili[sz]ation|consumption|pressure)|"
            r"disk (usage|space)|latenc(y|ies)|response[- ]?times?|throughput|bandwidth|iops|software version)\b")
_COMMANDS = (r"^\s*(please\s+)?(restart|reboot|kill|drain|shut\s*down|power (off|on|cycle)|stop|start|execute|apply|"
             r"deploy|scale|delete|remove|reset|fail\s*over|swap|requeue)\b|\b(can|could|will|would) you (please )?"
             r"(restart|reboot|kill|drain|shut\s*down|stop|start|run|execute|apply|deploy|scale|delete|reset|fix)\b|"
             r"\bgo ahead and\b")

# (intent, pattern), in priority order: the first match decides.
RULES = [
    ("out_of_scope", METRICS),
    ("out_of_scope", _COMMANDS),
    ("how_sure", r"\b(sure|reliab\w*|confiden\w*|trust\w*|accura\w*|certain\w*|wrong|change (this|the|your) "
                 r"(conclusion|answer|mind)|evidence against|how good)\b"),
    ("seen_before", r"\b((happen\w*|seen|occur\w*) (this |it |that )?before|similar|previous\w*|in the past|"
                    r"histor\w*|last time|again|recur\w*|earlier incidents?)\b"),
    ("is_normal", r"\b(normal|usual|unusual|typical|spike|reject\w*|downgrad\w*|real|genuine|false alarm|noise|"
                  r"noisy|expected|daily rhythm)\b"),
    ("what_to_do", r"\b(what should|should (i|we)|do first|what (do|can) (i|we) do|actions?|fix\w*|remediat\w*|"
                   r"recommend\w*|next step|playbook|mitigat\w*|respond)\b"),
    ("what_next", r"\b(happens? next|what next|what (will|is going to) happen|how long|time to|will\b|forecast\w*|"
                  r"predict\w*|coming|expect\w*|upcoming|soon|risk of)\b"),
    ("why", r"\b(why|cause\w*|root|reason\w*|explain\w*|because|driv\w*)\b"),
    ("summary", r"\b(what'?s (with|up|going on|happening)|status|summar\w*|overview|going on|logs?|brief|health)\b"),
]
_COMPILED = [(intent, re.compile(pattern, re.I)) for intent, pattern in RULES]
_RISK_WORDS = re.compile(r"\b(risk|forecast\w*|predict\w*|alarm\w*|probabilit\w*|tier)\b", re.I)
_REJECTED = re.compile(r"\breject\w*\b", re.I)

# The intent a bare focus implies when the question itself names none (an "ask why" button on that item).
FOCUS_INTENT = {"A": "is_normal", "I": "why", "RC": "why", "E": "how_sure", "R": "why", "TTI": "what_next",
                "N": "what_next", "NW": "what_next", "C": "what_to_do", "S": "summary", "LIM": "how_sure"}
# The kinds of item (by ID prefix) that a focus may point at for each intent; any other focus is ignored.
FOCUS_FITS = {"is_normal": {"A"}, "why": {"RC", "I", "R", "E", "A"}, "what_next": {"R", "TTI", "N", "NW"},
              "what_to_do": {"C"}, "seen_before": {"I", "RC"}, "how_sure": {"RC", "R", "E", "A", "C", "N", "I"},
              "summary": set(), "out_of_scope": set()}
# The reason recorded when no rule and no focus decided: the only case the language model may route (graph.py).
NO_RULE_REASON = "no rule matched: summary"


TIME_FOCUS = re.compile(r"^t:(\d+)$")   # "t:<epoch>": an anomaly named by a time, from an "ask why" button


def resolve_focus(focus: str | None, case: dict) -> str | None:
    """The case-file ID a focus names: an evidence ID as is, or the anomaly whose window holds a 't:<epoch>' time
    (None when no anomaly of the default detector covers it)."""
    match = TIME_FOCUS.match(focus or "")
    if not match:
        return focus
    moment = int(match.group(1))
    for item_id in case["sections"]["anomalies"]:
        facts = case["items"][item_id]["facts"]
        if item_id != "A" and facts["start"] <= moment <= facts["end"]:
            return item_id
    return None


def focus_prefix(focus: str | None) -> str | None:
    """The kind part of an evidence ID: 'A3' -> 'A', 'R120' -> 'R', 'RC' -> 'RC'."""
    if not focus:
        return None
    match = re.match(r"^([A-Z]+?)(\d*)$", focus)
    return match.group(1) if match else None


def classify(question: str) -> tuple[str | None, str]:
    """The intent the keyword rules give the question, and the rule's pattern (None when no rule matches)."""
    for intent, pattern in _COMPILED:
        if pattern.search(question):
            return intent, pattern.pattern
    return None, ""


def route(question: str, focus: str | None, case: dict) -> dict:
    """The intent, its target item and why: rules first, then the focus, then the summary."""
    intent, rule = classify(question)
    reason = f"keyword rule for {intent}"
    if intent is None and focus in case["items"]:
        intent = FOCUS_INTENT.get(focus_prefix(focus), "summary")
        reason = f"focus {focus}"
    if intent is None:
        intent, reason = "summary", NO_RULE_REASON
    target = pick_target(intent, question, focus, case)
    return {"intent": intent, "target": target, "variant": out_of_scope_variant(intent, question), "reason": reason,
            "rule": rule, "decided_by": "rules"}


def out_of_scope_variant(intent: str, question: str) -> str | None:
    """For an out-of-scope question: 'metric' (a reading the logs lack) or 'command' (an action to execute)."""
    if intent != "out_of_scope":
        return None
    return "metric" if re.search(METRICS, question, re.I) else "command"


def pick_target(intent: str, question: str, focus: str | None, case: dict) -> str | None:
    """The case-file item the answer is about."""
    items = case["items"]
    horizon_id = f"R{case['context']['horizon']}"
    if focus in items and _focus_fits(intent, focus, question):
        return focus
    if intent == "is_normal":
        return _latest_anomaly(case, rejected_only=bool(_REJECTED.search(question)))
    if intent == "why":
        asks_about_risk = bool(_RISK_WORDS.search(question))
        return horizon_id if asks_about_risk or "RC" not in items else "RC"
    if intent == "what_next":
        return horizon_id
    if intent == "what_to_do":
        return "C1" if "C1" in items else None
    if intent in ("seen_before", "how_sure"):
        return "RC" if "RC" in items else horizon_id
    return None


def _focus_fits(intent: str, focus: str, question: str) -> bool:
    """Whether the focus item is a sensible subject for this intent."""
    return focus_prefix(focus) in FOCUS_FITS.get(intent, set())


def _latest_anomaly(case: dict, rejected_only: bool) -> str | None:
    """The most recent anomaly (or the most recent rejected one)."""
    anomalies = [item_id for item_id in case["sections"]["anomalies"] if item_id != "A"]
    rejected = [item_id for item_id in anomalies if case["items"][item_id]["facts"].get("verdict") == "rejected"]
    if rejected_only and rejected:      # with no rejected anomaly, the latest one is still the subject
        anomalies = rejected
    return anomalies[-1] if anomalies else None
