"""Suggested questions, computed from the case file: what is worth asking at this replay moment.

Reads a case file; returns three to five questions, each with the evidence ID it is about (`focus`), so a click
sends the question together with its subject.
"""
from __future__ import annotations

MAX_SUGGESTIONS = 5                   # the brief: three to five chips; more would not fit on two rows
MIN_SUGGESTIONS = 3
ELEVATED_TIERS = ("High", "Medium")   # risk worth a "why is risk ...?" question; Low is the usual state


def suggestions(case: dict, asked_intent: str | None = None) -> list[dict]:
    """Three to five questions for this case, without repeating the intent just asked."""
    candidates = _candidates(case)
    fresh = [c for c in candidates if c["intent"] != asked_intent]
    chosen, seen = [], set()
    for candidate in fresh:
        if candidate["intent"] in seen:
            continue
        seen.add(candidate["intent"])
        chosen.append(candidate)
    if len(chosen) < MIN_SUGGESTIONS:     # too few distinct intents: allow a second question of the same intent
        unused = [c for c in fresh if c not in chosen]
        chosen += unused[:MIN_SUGGESTIONS - len(chosen)]
    return chosen[:MAX_SUGGESTIONS]


def _candidates(case: dict) -> list[dict]:
    """Every question the case supports, most telling first."""
    items = case["items"]
    horizon_id = f"R{case['context']['horizon']}"
    forecast = items.get(horizon_id, {}).get("facts", {})
    root = items.get("RC", {}).get("facts", {})
    anomalies = [a for a in case["sections"]["anomalies"] if a != "A"]
    rejected = [a for a in anomalies if items[a]["facts"]["verdict"] == "rejected"]
    confirmed = [a for a in anomalies if items[a]["facts"]["verdict"] == "confirmed"]
    out = [_ask("summary", "What's with your logs?", None)]
    if forecast.get("tier") in ELEVATED_TIERS:
        out.append(_ask("why", f"Why is risk {forecast['tier'].lower()}?", horizon_id))
    if root.get("named"):
        out.append(_ask("why", "Why did this happen?", "RC"))
    if "C1" in items:
        out.append(_ask("what_to_do", "What should I do first?", "C1"))
    if rejected:
        out.append(_ask("is_normal", "Why was this rejected?", rejected[-1]))
    elif confirmed:
        out.append(_ask("is_normal", "Is this a normal spike?", confirmed[-1]))
    if "I1" in items:
        out.append(_ask("seen_before", "Has this happened before?", "I1"))
    out.append(_ask("what_next", "What happens next?", horizon_id))
    out.append(_ask("how_sure", "How reliable is this?", "RC" if root.get("named") else horizon_id))
    return out


def _ask(intent: str, question: str, focus: str | None) -> dict:
    """One suggestion: the question, the intent it should route to, and the item it is about."""
    return {"intent": intent, "question": question, "focus": focus}
