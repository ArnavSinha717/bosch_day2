"""Checker: plain code that decides whether an answer may be shown. It runs on every answer, template or model.

Reads a draft (sentences, each with the evidence IDs it cites, and actions), the evidence it may cite (case-file
items, tool results and retrieved passages, by ID) and the replay time. Returns how many claims are backed and
every failure. A draft passes when:
    1. every cited ID exists in the evidence;
    2. every number, node name, time and line reference in a sentence appears in the evidence that sentence cites;
    3. every action is an action on a recommendation card;
    4. nothing cited is dated after the replay time, and a date in the text after it is labelled as a forecast;
    5. a sentence quoting an evaluation result says "measured in evaluation";
    6. a sentence citing the root cause does not state it as proven;
    7. the answer stays within the length limits;
    8. the answer cites every ID the question requires (the summary must cite the top recommendation card).
"""
from __future__ import annotations

import datetime as dt
import re

from app.advisor.evidence import citable_text, clock, day

MAX_SENTENCES = 5             # the answer shape: two to five sentences
MAX_SENTENCE_CHARS = 400      # one sentence of facts, not a paragraph
MAX_ANSWER_CHARS = 1400       # five full sentences fit; more does not read well in the side panel
EPOCH_MIN = 10**9             # integers above this in an item's facts are times (epoch seconds)

# The tokens a sentence is checked on. They are taken out of the text in this order (claim_tokens), so a time or a
# node name is never also read as a number.
CITATION = re.compile(r"\[[^\]]*\]")                                  # "[RC, I1]" as rendered after a sentence
LINE_REF = re.compile(r"\bL:\d+\b")                                   # a raw-line reference, "L:4282423"
DATE_TIME = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}))?")    # "2005-11-25" or "2005-11-25 09:47"
CLOCK = re.compile(r"(?<![\d:])\d{2}:\d{2}(?![\d:])")                  # "09:47", not part of "09:47:36"
NODE = re.compile(r"\bR\d{2}-M\d(?:-[A-Z0-9]+)*(?::[A-Z0-9]+(?:-[A-Z0-9]+)*)?")   # BGL: "R27-M0", "R27-M0-N4-I:J18-U11"
# A number with optional thousands commas, decimals and a percent sign; not the digits inside a word or an ID.
NUMBER = re.compile(r"(?<![\w.:,])(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w:])(?P<percent>%?)")
FORECAST_LABEL = re.compile(r"\b(forecast|within|estimate|predicted|next)\b", re.I)
MEASURED_LABEL = re.compile(r"measured in evaluation", re.I)

# The root cause is the error category that came first on the same nodes: an association, so a sentence about it
# that says "caused" must also say it is likely or a candidate.
PROVEN_CAUSE = re.compile(r"\bcaus(ed|ing)\b|\bresult(ed)? of\b|\bdue to\b", re.I)
HEDGE = re.compile(r"\b(likely|probabl\w*|candidate|suggest\w*|association|not proven|may|might)\b", re.I)


def check(draft: dict, evidence: dict[str, dict], asof: int, required: tuple[str, ...] = ()) -> dict:
    """Check a draft against its evidence and the IDs it must cite; returns passed, claims, backed, failures,
    the required IDs it left out and a one-line summary."""
    failures: list[str] = []
    sentences = draft.get("sentences", [])
    backed_sentences = 0
    for number, sentence in enumerate(sentences, start=1):
        problems = sentence_problems(sentence, evidence, asof)
        failures += [f"sentence {number}: {problem}" for problem in problems]
        if not problems:
            backed_sentences += 1
    action_problems = [action_problem(action, evidence) for action in draft.get("actions", [])]
    failures += [problem for problem in action_problems if problem]
    failures += length_problems(sentences)
    missing = missing_required(sentences, required)
    failures += [f"does not cite {item_id}, which this question requires" for item_id in missing]
    claims = len(sentences) + len(action_problems)
    backed = backed_sentences + sum(1 for problem in action_problems if not problem)
    return {"passed": not failures, "claims": claims, "backed": backed, "failures": failures,
            "missing_required": missing, "summary": f"checked: {backed} of {claims} claims backed"}


def missing_required(sentences: list[dict], required: tuple[str, ...]) -> list[str]:
    """The required IDs that no sentence cites."""
    cited = {item_id for sentence in sentences for item_id in sentence.get("cite", [])}
    return [item_id for item_id in required if item_id not in cited]


def sentence_problems(sentence: dict, evidence: dict[str, dict], asof: int) -> list[str]:
    """Everything wrong with one sentence: unknown or future citations, and facts its citations do not hold."""
    cited = list(dict.fromkeys(sentence.get("cite", [])))
    problems = [f"cites unknown ID {item_id}" for item_id in cited if item_id not in evidence]
    known = [evidence[item_id] for item_id in cited if item_id in evidence]
    problems += [f"cites {item['id']}, dated after the replay time" for item in known
                 if item.get("time") is not None and int(item["time"]) > int(asof)]
    text = CITATION.sub(" ", sentence.get("text", ""))
    found = claim_tokens(text)
    if any(found.values()) and not known:
        return problems + ["states facts but cites no evidence"]
    pool = evidence_pool(known)
    problems += [f"'{token}' is not in the cited evidence" for token in unbacked_tokens(text, found, pool)]
    problems += future_dates(text, asof)
    measured = [item["id"] for item in known if item["facts"].get("measured")]
    if measured and not MEASURED_LABEL.search(text):
        problems.append(f"quotes {measured[0]} without labelling it 'measured in evaluation'")
    if "RC" in cited and PROVEN_CAUSE.search(text) and not HEDGE.search(text):
        problems.append("states the root cause as proven; it is an association in time and place")
    return problems


def claim_tokens(text: str) -> dict[str, list]:
    """The checkable facts in a text: line references, dates, clock times, node names and numbers."""
    lines = LINE_REF.findall(text)
    text = LINE_REF.sub(" ", text)
    dates = [match.group(0) for match in DATE_TIME.finditer(text)]
    text = DATE_TIME.sub(" ", text)
    clocks = CLOCK.findall(text)
    text = CLOCK.sub(" ", text)
    nodes = NODE.findall(text)
    text = NODE.sub(" ", text)
    numbers = [(match.group("number"), bool(match.group("percent"))) for match in NUMBER.finditer(text)]
    return {"lines": lines, "dates": dates, "clocks": clocks, "nodes": nodes, "numbers": numbers}


def evidence_pool(items: list[dict]) -> dict:
    """What the cited items hold: their tokens as written, plus raw numbers and times from their facts."""
    text = "\n".join(citable_text(item) for item in items)
    found = claim_tokens(text)
    exact = {_number_value(token) for token, _ in found["numbers"]}
    raw: list[float] = []
    clocks = set(found["clocks"])
    dates = set(found["dates"]) | {date_time[:10] for date_time in found["dates"]}   # a date alone is also backed
    for value in _fact_numbers(items):
        if isinstance(value, int) and value > EPOCH_MIN:
            clocks.add(clock(value))
            dates |= {day(value), f"{day(value)} {clock(value)}"}
        elif isinstance(value, float):
            raw.append(value)
        else:
            exact.add(float(value))
    return {"text": text, "lines": set(found["lines"]), "nodes": set(found["nodes"]), "clocks": clocks,
            "dates": dates, "exact": exact, "raw": raw}


def unbacked_tokens(text: str, found: dict, pool: dict) -> list[str]:
    """The tokens of a sentence that the pool does not hold."""
    missing = [ref for ref in found["lines"] if ref not in pool["lines"] and ref not in pool["text"]]
    missing += [d for d in found["dates"] if d not in pool["dates"]]
    missing += [c for c in found["clocks"] if c not in pool["clocks"]]
    missing += [n for n in found["nodes"] if n not in pool["nodes"] and n not in pool["text"]]
    missing += [token + ("%" if percent else "") for token, percent in found["numbers"]
                if not number_backed(token, percent, pool)]
    return missing


def number_backed(token: str, percent: bool, pool: dict) -> bool:
    """A number is backed when the evidence writes it the same way, or a raw value rounds to it."""
    value = _number_value(token)
    if value in pool["exact"]:
        return True
    decimals = len(token.split(".")[1]) if "." in token else 0
    return any(_rounds_to(raw, value, decimals, percent) for raw in pool["raw"])


def _rounds_to(raw: float, value: float, decimals: int, percent: bool) -> bool:
    """Whether a raw value, rounded as the sentence wrote it, gives the value (a share 0..1 may be written as %)."""
    if round(raw, decimals) == value:
        return True
    return percent and abs(raw) <= 1 and round(raw * 100, decimals) == value


def future_dates(text: str, asof: int) -> list[str]:
    """Dates with a time after the replay time, in a sentence that does not label them as a forecast."""
    problems = []
    for match in DATE_TIME.finditer(text):
        if not match.group(2):
            continue
        moment = dt.datetime.strptime(match.group(0)[:16].replace("T", " "), "%Y-%m-%d %H:%M")
        epoch = int(moment.replace(tzinfo=dt.timezone.utc).timestamp())
        if epoch > int(asof) and not FORECAST_LABEL.search(text):
            problems.append(f"{match.group(0)} is after the replay time and not labelled as a forecast")
    return problems


def action_problem(action: dict, evidence: dict[str, dict]) -> str | None:
    """None when the action's text is an action on a recommendation card in the evidence."""
    cards = [item for item in evidence.values() if item["kind"] == "card"]
    on_cards = {text for card in cards for text in card["facts"]["actions"]}
    if action.get("text") in on_cards:
        return None
    return f"action '{action.get('text', '')[:60]}' is not on a recommendation card"


def length_problems(sentences: list[dict]) -> list[str]:
    """The answer's length limits."""
    problems = []
    if not sentences:
        problems.append("the answer is empty")
    if len(sentences) > MAX_SENTENCES:
        problems.append(f"{len(sentences)} sentences; at most {MAX_SENTENCES}")
    lengths = [len(sentence.get("text", "")) for sentence in sentences]
    too_long = [number for number, length in enumerate(lengths, start=1) if length > MAX_SENTENCE_CHARS]
    problems += [f"sentence {number} is over {MAX_SENTENCE_CHARS} characters" for number in too_long]
    if sum(lengths) > MAX_ANSWER_CHARS:
        problems.append(f"the answer is over {MAX_ANSWER_CHARS} characters")
    return problems


def _number_value(token: str) -> float:
    """'1,037' -> 1037.0."""
    return float(token.replace(",", ""))


def _fact_numbers(items: list[dict]) -> list:
    """Every int or float in the cited items' facts (booleans excluded)."""
    out = []
    stack = [item["facts"] for item in items] + [item["time"] for item in items if item.get("time") is not None]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out.append(value)
    return out
