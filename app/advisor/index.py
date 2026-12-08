"""Retrieval store: the reference passages the Advisor may quote, built once into a small JSON file.

    python -m app.advisor.index            # writes app/advisor/passages.json

Collections (BGL only):
    playbook         one passage per entry of playbook/playbook.yaml                       P:<entry id>
    past_incidents   one per incident of reports/incidents_bgl.json, one per demo case of
                     reports/demo_cases.json; each carries the time it ended                H:<incident>, H:case-<n>
    glossary         the 16 event types (description, examples, checks), the Skeptic's
                     checks, the risk patterns and the forecast tiers, from the code       G:<key>
    system_facts     the docs split by heading, plus a short list of what the system
                     cannot see or do                                                      D:<doc>#<n>

Every passage has an ID, a collection, a title, text, a source and `end` (epoch seconds or None). A past incident
is retrievable only once it ended before the replay time (`retrieve`). Passages that quote evaluation results are
marked `measured`, so an answer can label them "measured in evaluation".
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.advisor.evidence import clock, day, duration, plural  # noqa: E402
from app.advisor.search import Bm25  # noqa: E402

PASSAGES_PATH = Path(__file__).resolve().parent / "passages.json"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
SYSTEM = "bgl"
COLLECTIONS = ("playbook", "past_incidents", "glossary", "system_facts")
FACT_DOCS = ("DAY1.md", "DASHBOARD.md", "PREDICTION.md")   # the docs that describe the BGL system as built
MAX_PASSAGE_CHARS = 900       # long sections are cut: a passage is read as context, not as a page
MAX_RESULTS = 4               # the brief's cap on passages per answer
MIN_SCORE = 1.0               # below this BM25 score a match shares only a common word or two
RELATIVE_SCORE = 0.35         # keep passages scoring at least this share of the best one
MEASURED = re.compile(r"\d+(?:\.\d+)?%|\b0\.\d{2,}\b|\|\s*\d")   # percentages, decimals, table numbers

# What the logs and the system cannot provide. Written as statements, with no numbers.
LIMITS = [
    ("What the logs do not contain", "The BGL logs carry no CPU, memory-usage, disk-usage, latency, response-time or "
     "software-version readings. LogPulse cannot say whether CPU or memory use is high. What it can say comes from "
     "log lines: counts of error-like lines per service, event types such as timeouts or resource exhaustion, and "
     "how unusual those counts are against the hours before."),
    ("LogPulse never executes actions", "LogPulse only reads logs and recommends. It never restarts, drains, reboots, "
     "scales or changes anything. An operator approves and carries out every action on a recommendation card."),
    ("The forecast is system-level", "The forecast answers one question: will a new incident start anywhere in the "
     "system within the horizon? It does not name a node, a fault type or a countdown. Time to incident is an "
     "estimate from the shortest horizon at High or Medium risk."),
    ("Root cause is association", "The root cause is the event type that came first and led on the same nodes: an "
     "association in time and place, not a proven cause. Its confidence levels are rule-of-thumb thresholds."),
    ("The node watchlist is experimental", "The node watchlist ranks nodes by their own recent error-like lines. It "
     "is labelled experimental: on the validation period its top nodes did not alert more often than a random node."),
    ("Replay sees only the past", "Every answer uses only what was logged before the replay time. Benchmark labels "
     "are never an input and stay hidden."),
]


# ------------------------------------------------------------------ building the store
def build() -> list[dict]:
    """Every passage of every collection, in a fixed order."""
    return [*playbook_passages(), *incident_passages(), *demo_case_passages(), *glossary_passages(),
            *doc_passages(), *limit_passages()]


def passage(passage_id: str, collection: str, title: str, text: str, source: str, end: int | None = None,
            measured: bool | None = None) -> dict:
    """One passage in the store's shape. A system-facts passage counts as measured when it quotes numbers."""
    text = " ".join(plain_text(text).split())
    if len(text) > MAX_PASSAGE_CHARS:
        text = text[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] + " …"
    if measured is None:
        measured = collection == "system_facts" and bool(MEASURED.search(text))
    return {"id": passage_id, "collection": collection, "title": title, "text": text, "source": source,
            "end": end, "measured": measured}


def plain_text(markdown: str) -> str:
    """Markdown as plain sentences: no emphasis, code marks, list bullets or table rules."""
    lines = []
    for line in markdown.splitlines():
        line = line.strip()
        if re.fullmatch(r"\|?[\s:|-]+\|?", line):
            continue
        line = re.sub(r"^([-*]|\d+\.)\s+", "", line)
        line = line.strip("|").replace(" | ", "; ")
        lines.append(line.replace("**", "").replace("`", ""))
    return "\n".join(lines)


def playbook_passages() -> list[dict]:
    """One passage per playbook entry: pattern, actions with approval tags, checks."""
    from app.recommend.match import entries
    out = []
    for entry in entries():
        steps = "; ".join(f"{action['text']} ({_approval(action)})" for action in entry["actions"])
        text = (f"{entry['pattern']} Component: {entry['component']}. Actions: {steps}. "
                f"Checks: {'; '.join(entry.get('checks', []))}.")
        out.append(passage(f"P:{entry['id']}", "playbook", f"Playbook: {entry['id']}", text,
                           "playbook/playbook.yaml"))
    return out


def _approval(action: dict) -> str:
    return "needs approval" if action["needs_approval"] else "no approval needed"


def _short_name(category: str) -> str:
    """The event type's short display name, e.g. 'network errors'."""
    from lp2.playbook import SHORT_CAT
    return SHORT_CAT.get(category, category)


def incident_passages() -> list[dict]:
    """One passage per correlated incident of the BGL history, ending when the incident ended."""
    incidents = json.loads((REPORTS / f"incidents_{SYSTEM}.json").read_text(encoding="utf-8"))
    out = []
    for incident in incidents:
        by_lines = sorted(incident["steps"], key=lambda step: -step["lines"])
        main = _short_name(by_lines[0]["category"])
        title = f"Past incident: {main}, {day(incident['start'])}"
        out.append(passage(f"H:{incident['incident']}", "past_incidents", title, _incident_text(incident, by_lines),
                           f"reports/incidents_{SYSTEM}.json", end=int(incident["end"])))
    return out


def _incident_text(incident: dict, by_lines: list[dict]) -> str:
    """When, how long, how big, which event type came first and which were involved, and the label it got later."""
    first = min(incident["steps"], key=lambda step: step["t_offset_min"])
    event_types = ", ".join(_short_name(step["category"]) for step in by_lines)
    return (f"{_short_name(by_lines[0]['category'])} incident on {day(incident['start'])} from "
            f"{clock(incident['start'])} UTC, lasting {duration(incident['duration_min'])}: "
            f"{plural(incident['lines'], 'line')} on {plural(incident['entities'], 'midplane')}. "
            f"First event type: {_short_name(first['category'])}. Event types: {event_types}. "
            f"Labelled afterwards as {incident['alert_label']}.")


def demo_case_passages() -> list[dict]:
    """One passage per evaluation demo case (warned, missed, false alarm), ending when its incident ended."""
    cases = json.loads((REPORTS / "demo_cases.json").read_text(encoding="utf-8"))[SYSTEM]
    horizon = duration(cases["horizon_min"])
    out = []
    for number, case in enumerate(cases["cases"], start=1):
        incident = case.get("incident")
        if incident:
            outcome = f"the {horizon} forecast missed it"
            if case["kind"] == "warned":
                outcome = f"the {horizon} forecast warned {case['first_alarm_lead_min']:g} min ahead"
            text = (f"Evaluation case ({case['kind'].replace('_', ' ')}): {incident['label']} incident on "
                    f"{day(incident['onset'])} at {clock(incident['onset'])} UTC, {plural(incident['lines'], 'line')}; "
                    f"{outcome}.")
            end = int(incident["end"])
        else:
            card = case["card"]
            text = (f"Evaluation case (false alarm): on {day(case['at'])} at {clock(case['at'])} UTC the {horizon} "
                    f"forecast was {card['tier']} ({card['probability']:g}) and no incident followed.")
            end = int(case["at"]) + cases["horizon_min"] * 60     # a false alarm is settled once its horizon passed
        out.append(passage(f"H:case-{number}", "past_incidents", f"Evaluation case {number}: {case['kind']}",
                           text, "reports/demo_cases.json", end=end, measured=True))
    return out


def glossary_passages() -> list[dict]:
    """The event types, the Skeptic's checks, the risk patterns and the forecast tiers, from the code."""
    return [*_event_type_passages(), _skeptic_passage(), _patterns_passage(), _tiers_passage()]


def _event_type_passages() -> list[dict]:
    """One passage per event type: example messages, checks and the playbook's first action."""
    from lp2.playbook import ACTIONS, NEXT_ACTION
    from lp2.semantic import CATEGORIES
    out = []
    for name, _, examples in CATEGORIES:
        checks = "; ".join(ACTIONS.get(name, ("", []))[1])
        quoted = ", ".join(repr(example) for example in examples)
        text = (f"{_short_name(name)} ({name}): log messages such as {quoted}. Checks: {checks or 'none listed'}. "
                f"First action in the playbook: {NEXT_ACTION.get(name, 'watch the trend')}.")
        out.append(passage(f"G:{name}", "glossary", f"Event type: {_short_name(name)}", text,
                           "lp2/semantic.py, lp2/playbook.py"))
    return out


def _skeptic_passage() -> dict:
    """The Skeptic's four checks and verdict rule, with the thresholds read from its configuration."""
    from app import skeptic
    checks = ("persistence (at least {persistence_min_bins} five-minute bins), agreement (a second detector also "
              "flags the region), daily rhythm (the peak reaches the {rhythm_percentile}th percentile for its hour of "
              "day in the training period) and noise (one routine message type making up {share:.0%} or more of the "
              "lines)").format(share=skeptic.CONFIG["noise_top_share"], **skeptic.CONFIG)
    text = (f"The Skeptic checks every anomaly the detector flags: {checks}. Verdict: {skeptic.RULE}. "
            "A normal spike is one that the daily rhythm explains.")
    return passage("G:skeptic", "glossary", "The Skeptic's checks", text, "app/skeptic.py")


def _patterns_passage() -> dict:
    from lp2.playbook import PATTERNS
    text = "Risk patterns group the forecast's Shapley drivers: " + ", ".join(PATTERNS.values()) + "."
    return passage("G:patterns", "glossary", "Risk patterns", text, "lp2/playbook.py")


def _tiers_passage() -> dict:
    from lp2.uidata import TIER_BUDGETS
    budgets = ", ".join(f"{tier} at most {budget:g} false alarms per day" for tier, budget in TIER_BUDGETS.items())
    text = (f"Forecast tiers are cut on validation data by false-alarm budgets: {budgets}; Low otherwise. "
            "A tier's confidence is the share of its past forecasts that were followed by an incident.")
    return passage("G:tiers", "glossary", "Forecast tiers", text, "lp2/uidata.py")


def doc_passages() -> list[dict]:
    """The BGL docs split by heading; sections mostly about Thunderbird are left out (BGL scope)."""
    docs = [DOCS / name for name in FACT_DOCS] + sorted((DOCS / "explain").glob("*.md"))
    out = []
    for path in docs:
        if not path.exists():
            continue
        stem = path.stem.upper()
        for number, (heading, body) in enumerate(_sections(path.read_text(encoding="utf-8")), start=1):
            if body.count("Thunderbird") > body.count("BGL"):
                continue
            out.append(passage(f"D:{stem}#{number}", "system_facts", f"{path.name}: {heading}", body,
                               str(path.relative_to(ROOT))))
    return out


def _sections(markdown: str) -> list[tuple[str, str]]:
    """(heading, body) for every '##' or '###' section with a body."""
    out, heading, body = [], None, []
    for line in markdown.splitlines():
        match = re.match(r"^#{2,3}\s+(.*)", line)
        if match:
            if heading and "".join(body).strip():
                out.append((heading, "\n".join(body)))
            heading, body = match.group(1).strip(), []
        elif heading is not None:
            body.append(line)
    if heading and "".join(body).strip():
        out.append((heading, "\n".join(body)))
    return out


def limit_passages() -> list[dict]:
    """What the logs and the system cannot provide."""
    return [passage(f"D:limits#{number}", "system_facts", title, text, "app/advisor/index.py")
            for number, (title, text) in enumerate(LIMITS, start=1)]


def write(path: Path = PASSAGES_PATH) -> list[dict]:
    """Build the store and save it as JSON."""
    passages = build()
    path.write_text(json.dumps({"system": SYSTEM, "passages": passages}, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return passages


# ------------------------------------------------------------------ reading and searching the store
@lru_cache(maxsize=1)
def passages() -> tuple[dict, ...]:
    """The saved store; built in memory when the JSON file is missing."""
    if PASSAGES_PATH.exists():
        return tuple(json.loads(PASSAGES_PATH.read_text(encoding="utf-8"))["passages"])
    return tuple(build())


@lru_cache(maxsize=len(COLLECTIONS))
def _collection_index(collection: str) -> tuple[tuple[dict, ...], Bm25]:
    """One collection's passages and a BM25 index over their titles and texts, built once."""
    rows = tuple(p for p in passages() if p["collection"] == collection)
    return rows, Bm25([f"{p['title']} {p['text']}" for p in rows])


def visible(row: dict, asof: int) -> bool:
    """A passage is visible at the replay time unless it describes something that had not ended by then."""
    return row["end"] is None or int(row["end"]) < int(asof)


def retrieve(query: str, collections: list[str], asof: int, limit: int = MAX_RESULTS) -> list[dict]:
    """The best passages for the query in the given collections, never one that ended after `asof`."""
    scored = []
    for collection in collections:
        rows, index = _collection_index(collection)
        scored += [(score, row) for score, row in zip(index.scores(query), rows) if visible(row, asof)]
    if not scored:
        return []
    best = max(score for score, _ in scored)
    floor = max(MIN_SCORE, RELATIVE_SCORE * best)
    strong = [(score, row) for score, row in scored if score >= floor]
    strong.sort(key=lambda pair: -pair[0])
    return [{**row, "score": round(score, 3)} for score, row in strong[:limit]]


def by_id(passage_id: str) -> dict | None:
    """One passage by its ID."""
    return next((p for p in passages() if p["id"] == passage_id), None)


def by_title(title: str) -> dict | None:
    """One passage by its exact title (doc sections are numbered, so a title survives edits above it)."""
    return next((p for p in passages() if p["title"] == title), None)


if __name__ == "__main__":
    written = write()
    counts = {c: sum(1 for p in written if p["collection"] == c) for c in COLLECTIONS}
    print(f"wrote {len(written)} passages to {PASSAGES_PATH.relative_to(ROOT)}: {counts}")
