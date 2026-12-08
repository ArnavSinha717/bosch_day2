"""Template answers: the rules path of `compose`. One function per intent, filled only from the evidence.

Reads the route (intent and target), the case file, the tool results and the retrieved passages, all as evidence
items by ID. Returns a draft: sentences (each with the IDs it cites), actions copied from a card, and the next step.
Every number, time and node name in a sentence is copied from an item that sentence cites, so the checker can
verify it; numbers are never typed into the wording.
"""
from __future__ import annotations

import re

from app.advisor.checker import MAX_SENTENCES
from app.advisor.evidence import plural, when

PLACEHOLDER_DOT = "\u2024"   # one-dot leader: stands in for the dots of 'e.g.' while a passage is split into sentences
MIN_NUMBERS = 2             # a sentence quoting a measurement states at least a value and what it is out of

# What each intent's writer returns: the sentences, the actions copied from a card, and the next step.
Writing = tuple[list[dict], list[dict], dict]


def say(text: str, *cite: str | None) -> dict:
    """One sentence and the evidence IDs it rests on (None IDs are dropped)."""
    return {"text": text, "cite": [item_id for item_id in cite if item_id]}


def split_sentences(text: str) -> list[str]:
    """A passage's sentences ('e.g.' and 'i.e.' do not end one)."""
    guarded = text.replace("e.g.", f"e{PLACEHOLDER_DOT}g{PLACEHOLDER_DOT}")
    guarded = guarded.replace("i.e.", f"i{PLACEHOLDER_DOT}e{PLACEHOLDER_DOT}")
    parts = [part.replace(PLACEHOLDER_DOT, ".").rstrip(".") for part in guarded.split(". ")]
    return [part + "." for part in parts if part.strip()]


def first_sentences(text: str, count: int = 1) -> str:
    """The first `count` sentences of a passage."""
    return " ".join(split_sentences(text)[:count])


def clause_after(text: str, marker: str) -> str:
    """The words after `marker`, up to the end of that sentence."""
    after_marker = text.split(marker, 1)[1]
    return after_marker.split(". ", 1)[0].rstrip(".")


def sentence_with_numbers(text: str) -> str:
    """The first sentence of a passage that states a measurement (two numbers or more), else its first sentence."""
    numbered = [s for s in split_sentences(text) if len(re.findall(r"\d+(?:\.\d+)?", s)) >= MIN_NUMBERS]
    return numbered[0] if numbered else first_sentences(text)


class Composer:
    """Writes the template answer for one routed question."""

    def __init__(self, route: dict, case: dict, evidence: dict[str, dict]):
        self.route, self.case, self.evidence = route, case, evidence
        self.items = case["items"]
        self.asof = case["context"]["asof"]
        self.horizon_id = f"R{case['context']['horizon']}"
        self.kind = case["context"]["entity_kind"]

    def draft(self) -> dict:
        """The draft for the routed intent."""
        writer = getattr(self, f"_{self.route['intent']}")
        sentences, actions, next_step = writer()
        return {"sentences": sentences[:MAX_SENTENCES], "actions": actions, "next_step": next_step}

    def has(self, item_id: str | None) -> bool:
        """Whether the item can be cited in this answer."""
        return bool(item_id) and item_id in self.evidence

    def text(self, item_id: str) -> str:
        """The item's sentence of facts."""
        return self.evidence[item_id]["text"]

    def detail(self, item_id: str, prefix: str) -> str | None:
        """The item's detail sentence that starts with `prefix`, if any."""
        if not self.has(item_id):
            return None
        return next((d for d in self.evidence[item_id]["details"] if d.startswith(prefix)), None)

    def quote(self, passage_id: str, sentence: str) -> str:
        """A sentence from a passage, labelled when the passage quotes an evaluation result."""
        if self.evidence[passage_id]["facts"].get("measured"):
            return f"Measured in evaluation: {sentence}"
        return sentence

    def passages(self, collection: str | None = None) -> list[str]:
        """IDs of the retrieved passages, best first (optionally from one collection)."""
        rows = [item for item in self.evidence.values() if item["kind"] == "passage"]
        return [row["id"] for row in rows if collection is None or row["facts"]["collection"] == collection]

    # ---------------------------------------------------------------- summary
    def _summary(self) -> Writing:
        """Anomalies and their verdicts, the latest confirmed one, the incident and its cause, the risk, card 1."""
        out = [say(self.text("A"), "A")]
        confirmed = [a for a in self.case["sections"]["anomalies"]
                     if a != "A" and self.items[a]["facts"]["verdict"] == "confirmed"]
        if confirmed:
            facts = self.items[confirmed[-1]]["facts"]
            out.append(say(f"The latest confirmed anomaly ran from {when(facts['start'], self.asof)} to "
                           f"{when(facts['end'], self.asof)} UTC.", confirmed[-1]))
        out.append(self._incident_and_cause())
        out.append(say(self.text(self.horizon_id), self.horizon_id))
        if self.has("C1"):
            card = self.items["C1"]["facts"]
            out.append(say(f"First recommendation card, {card['title'].lower()}: {card['wording']}", "C1"))
        open_id = "I1" if self.has("I1") else "A"
        return out, [], {"text": "Open the main incident on the Correlation tab", "open": open_id}

    def _incident_and_cause(self) -> dict:
        """One sentence on the main incident and its likely root cause."""
        if not self.has("I1"):
            cite = "RC" if self.has("RC") else None
            return say("No significant error-level incident is active in the window.", cite)
        incident = self.items["I1"]["facts"]
        root = self.items["RC"]["facts"] if self.has("RC") else {}
        lead = (f"The main incident is {incident['name'].lower()} on {plural(incident['entities'], self.kind)} since "
                f"{when(incident['start'], self.asof)} UTC")
        if not root.get("named"):
            return say(lead + "; no root cause was named.", "I1", "RC")
        return say(f"{lead}; the likely root cause is {root['name'].lower()} ({root['confidence']} confidence), first "
                   f"seen on {root['first_entity']}.", "I1", "RC")

    # ---------------------------------------------------------------- is it normal
    def _is_normal(self) -> Writing:
        """The anomaly, how its bin compares with the daily rhythm, a failed Skeptic check and the verdict rule."""
        target = self.route["target"]
        out = []
        if self.has(target):
            out.append(say(self.text(target), target))
        else:
            out.append(say(self.text("A"), "A"))
        if self.has("CMP"):
            out.append(say(self.text("CMP"), "CMP"))
        failed = self._failed_check_note(target)
        if failed:
            out.append(say(f"Skeptic note: {failed}", target))
        if self.has("G:skeptic"):
            rule = clause_after(self.text("G:skeptic"), "Verdict: ")
            out.append(say(f"The Skeptic's verdict rule: {rule}.", "G:skeptic"))
        return out, [], {"text": "Open the anomaly on the Overview plot", "open": target or "A"}

    def _failed_check_note(self, target: str | None) -> str | None:
        """The first Skeptic note of a failed check (the daily rhythm one is already covered by CMP)."""
        if not self.has(target):
            return None
        notes = self.evidence[target]["details"]
        failed = [n for n in notes if "Failed" in n and not n.startswith("Daily rhythm")]
        return failed[0] if failed else None

    # ---------------------------------------------------------------- why
    def _why(self) -> Writing:
        """The root cause, one piece of evidence for and one against, the log search and the limit of the method."""
        target = self.route["target"] or "RC"
        if target.startswith("R") and target != "RC":
            return self._why_risk(target)
        out = [say(self.text("RC"), "RC")]
        evidence_rows = [i for i in self.case["sections"]["correlation"] if i.startswith("E")]
        support = [e for e in evidence_rows if self.items[e]["facts"]["stance"] == "for"
                   and self.items[e]["facts"]["kind"] != "first_line"]
        against = [e for e in evidence_rows if self.items[e]["facts"]["stance"] == "against"]
        for item_id in support[:1] + against[:1]:
            out.append(say(self.text(item_id), item_id))
        if self.has("LOG"):
            out.append(say(self.text("LOG"), "LOG"))
        limit = self._limit_about("not proven cause")
        if limit:
            out.append(say(self.text(limit), limit))
        return out, [], {"text": "See the evidence graph on the Correlation tab", "open": "RC"}

    def _why_risk(self, target: str) -> Writing:
        """The forecast, its risk patterns, top drivers and measured confidence."""
        out = [say(self.text(target), target)]
        for prefix in ("Risk patterns", "Top drivers", "Measured"):
            line = self.detail(target, prefix)
            if line:
                out.append(say(line, target))
        if not self.evidence[target]["facts"].get("available") and self.has("TTI"):
            out.append(say(self.text("TTI"), "TTI"))
        return out, [], {"text": "See the drivers on the Prediction tab", "open": target}

    def _limit_about(self, phrase: str) -> str | None:
        """The ID of the investigation's limit that mentions `phrase`."""
        return next((i for i in self.case["sections"]["correlation"]
                     if i.startswith("LIM") and phrase in self.items[i]["text"]), None)

    # ---------------------------------------------------------------- what next
    def _what_next(self) -> Writing:
        """The forecast, its measured confidence, the time-to-incident estimate, other horizons and the watchlist."""
        target = self.horizon_id
        out = [say(self.text(target), target)]
        measured = self.detail(target, "Measured")
        if measured:
            out.append(say(measured, target))
        out.append(say(self.text("TTI"), "TTI"))
        others = [i for i in self.case["sections"]["prediction"]
                  if i.startswith("R") and i != target and self.items[i]["facts"].get("available")]
        if others:
            parts = [self._horizon_phrase(item_id) for item_id in others]
            out.append(say("Other horizons: " + "; ".join(parts) + ".", *others))
        watch = next((item_id for item_id in ("N1", "NW") if self.has(item_id)), None)
        if watch:
            out.append(say(self.text(watch), watch))
        return out, [], {"text": "Open the risk chart on the Prediction tab", "open": target}

    def _horizon_phrase(self, item_id: str) -> str:
        """'Low (0.06) within 1 h' for a forecast item."""
        facts = self.items[item_id]["facts"]
        within = self.items[item_id]["title"].split(", ")[1]      # the title is "Forecast, <duration>"
        return f"{facts['tier']} ({facts['probability']:.2f}) within {within}"

    # ---------------------------------------------------------------- what to do
    def _what_to_do(self) -> Writing:
        """The top card, its steps, why it was chosen, the playbook's checks and that LogPulse never executes."""
        target = self.route["target"]
        if not self.has(target):
            out = [say("There is no recommendation card at this moment.", None),
                   say(self.text(self.horizon_id), self.horizon_id)]
            return out, [], {"text": "Watch the risk on the Prediction tab", "open": self.horizon_id}
        card = self.evidence[target]
        steps = [d for d in card["details"] if d.startswith("Step ")]
        out = [say(card["text"], target)]
        if steps:
            out.append(say("; ".join(steps[:3]) + ".", target))
        cause = next((d for d in card["details"] if "came first" in d), None)
        if cause:
            out.append(say(cause, target))
        entry = f"P:{card['facts']['playbook']}"
        if self.has(entry):
            checks = self.evidence[entry]["text"].split("Checks: ")[-1]
            out.append(say(f"The playbook entry {card['facts']['playbook']} lists these checks: {checks}", entry))
        if self.has("D:limits#2"):
            out.append(say(first_sentences(self.text("D:limits#2"), 2), "D:limits#2"))
        actions = [{"text": text, "needs_approval": approval, "card": target}
                   for text, approval in zip(card["facts"]["actions"], card["facts"]["needs_approval"])]
        return out, actions, {"text": "Work through the card's steps; steps that need approval wait for an operator",
                              "open": target}

    # ---------------------------------------------------------------- seen before
    def _seen_before(self) -> Writing:
        """How many earlier incidents of the same kind ended before this one, and the latest of them."""
        if not self.has("SIM"):
            out = [say("There is no active incident in the window to compare with earlier ones.", None)]
            return out, [], {"text": "Ask again when an incident is active", "open": "A"}
        out = [say(self.text("SIM"), "SIM")]
        history = self.passages("past_incidents")
        for passage_id in history[:2]:
            out.append(say(self.quote(passage_id, first_sentences(self.text(passage_id))), passage_id))
        open_id = history[0] if history else "SIM"
        return out, [], {"text": "Compare with the latest earlier incident", "open": open_id}

    # ---------------------------------------------------------------- how sure
    def _how_sure(self) -> Writing:
        """The root cause's rule-based confidence, what would change it, and the forecast's measured confidence."""
        out = []
        if self.has("RC") and self.items["RC"]["facts"].get("named"):
            root = self.items["RC"]["facts"]
            out.append(say(f"The root cause, {root['name'].lower()}, is rated {root['confidence']} confidence "
                           f"(score {root['score']:.2f}); these levels are rule-of-thumb thresholds, not measured "
                           f"accuracy.", "RC"))
            out += self._what_would_change(root)
        measured = self.detail(self.horizon_id, "Measured: ")
        if measured:
            out.append(say(f"The forecast's confidence is measured: {measured[len('Measured: '):]}", self.horizon_id))
        measured_fact = self._measured_passage()
        if measured_fact:
            sentence = sentence_with_numbers(self.text(measured_fact))
            out.append(say(self.quote(measured_fact, sentence), measured_fact))
        if not out:
            out.append(say(self.text(self.horizon_id), self.horizon_id))
        return out, [], {"text": "Read the evidence against on the Correlation tab", "open": "RC"}

    def _measured_passage(self) -> str | None:
        """The system-facts passage on the forecast's known weaknesses, else the best measured one."""
        measured = [p for p in self.passages("system_facts") if self.evidence[p]["facts"].get("measured")]
        weaknesses = [p for p in measured if self.evidence[p]["title"].endswith("Known weaknesses")]
        return (weaknesses or measured or [None])[0]

    def _what_would_change(self, root: dict) -> list[dict]:
        """The first evidence against the root cause, and the runner-up category."""
        against = [i for i in self.case["sections"]["correlation"]
                   if i.startswith("E") and self.items[i]["facts"]["stance"] == "against"]
        out = []
        if against:
            reason = self.text(against[0])[len("Against: "):]
            out.append(say(f"What would change it: {reason}", against[0]))
        if root.get("alternatives"):
            alternative = root["alternatives"][0]
            out.append(say(f"The runner-up is {alternative['name'].lower()} at {alternative['score']:.2f}.", "RC"))
        return out

    # ---------------------------------------------------------------- out of scope
    def _out_of_scope(self) -> Writing:
        """The fixed honest answer: what the logs lack, what they can say instead, and that LogPulse never acts."""
        cannot = say(first_sentences(self.text("D:limits#1")), "D:limits#1")
        never = say(first_sentences(self.text("D:limits#2"), 2), "D:limits#2")
        instead = self._log_derived_instead()
        if self.route.get("variant") == "command":      # asked to act: say first that LogPulse never does
            out = [never, instead, cannot]
        else:
            out = [cannot, instead, never]
        return [s for s in out if s], [], {"text": "Ask what the logs show instead", "open": "S"}

    def _log_derived_instead(self) -> dict | None:
        """What the system can say from log lines: service health, and the forecast's risk patterns."""
        parts, cite = [], []
        if self.has("S"):
            parts.append(self.text("S"))
            cite.append("S")
        patterns = self.detail(self.horizon_id, "Risk patterns")
        if patterns:
            parts.append(patterns)
            cite.append(self.horizon_id)
        if not parts:
            return None
        return say("What LogPulse can say instead comes from log lines. " + " ".join(parts), *cite)
