"""Evidence items: the unit every Advisor answer cites, and the formatting shared by the case file and the answers.

Reads nothing; returns plain dicts and strings.

An item is a plain dict with a stable ID (for example `A2`, `RC`, `R120`, `C1`, `L:4282423`), a kind, a title, one
sentence of facts (`text`), optional extra sentences (`details`), the raw values behind them (`facts`), the latest
time it refers to (`time`, epoch seconds, never after the replay time), an optional confidence on a common
High / Medium / Low scale, and the dashboard location that shows it (`link`).
"""
from __future__ import annotations

import datetime as dt

# Each source's own confidence words, mapped onto one scale so an answer can report its weakest link.
CONFIDENCE_RANK = {"High": 3, "Medium": 2, "Low": 1}
VERDICT_CONFIDENCE = {"confirmed": "High", "downgraded": "Medium", "rejected": "Low"}
FORECAST_CONFIDENCE = {"Strong": "High", "Moderate": "Medium", "Weak": "Low"}
ROOT_CAUSE_CONFIDENCE = {"High": "High", "Medium": "Medium", "Low": "Low", "Insufficient evidence": "Low"}


def make_item(item_id: str, kind: str, title: str, text: str, *, details: list[str] | None = None,
              facts: dict | None = None, time: int | None = None, link: dict | None = None,
              confidence: dict | None = None) -> dict:
    """One evidence item in the shape every part of the Advisor reads."""
    return {"id": item_id, "kind": kind, "title": title, "text": text, "details": details or [],
            "facts": facts or {}, "time": time, "link": link or {}, "confidence": confidence}


def confidence(level: str | None, source: str) -> dict | None:
    """A confidence on the common scale, with the wording of the source it came from; None when not rated."""
    if level not in CONFIDENCE_RANK:
        return None
    return {"level": level, "source": source}


def utc(epoch: int) -> dt.datetime:
    """Epoch seconds as a UTC datetime."""
    return dt.datetime.fromtimestamp(int(epoch), dt.timezone.utc)


def clock(epoch: int) -> str:
    """HH:MM in UTC."""
    return utc(epoch).strftime("%H:%M")


def day(epoch: int) -> str:
    """YYYY-MM-DD in UTC."""
    return utc(epoch).strftime("%Y-%m-%d")


def when(epoch: int, asof: int) -> str:
    """HH:MM when on the replay day, otherwise YYYY-MM-DD HH:MM (all UTC)."""
    if day(epoch) == day(asof):
        return clock(epoch)
    return f"{day(epoch)} {clock(epoch)}"


def count(n: int | float) -> str:
    """A whole number with thousands separators."""
    return f"{int(round(float(n))):,}"


def plural(n: int, word: str, many: str | None = None) -> str:
    """'1 midplane', '3 midplanes'; `many` for irregular plurals ('anomaly', 'anomalies')."""
    if int(n) == 1:
        return f"{count(n)} {word}"
    return f"{count(n)} {many or word + 's'}"


def duration(minutes: float) -> str:
    """A duration in words: '45 min', '2 h', '1.5 h', '3.2 days'."""
    if minutes < 1:
        return "under a minute"
    if minutes < 90:
        return f"{minutes:.0f} min"
    if minutes < 48 * 60:
        hours = minutes / 60
        return f"{hours:.0f} h" if hours == int(hours) else f"{hours:.1f} h"
    return f"{minutes / 1440:.1f} days"


def citable_text(item: dict) -> str:
    """All the text an answer citing this item may draw facts from: its sentences and its raw values."""
    parts = [item["title"], item["text"], *item["details"]]
    parts += [str(value) for value in _flat_values(item["facts"])]
    return "\n".join(parts)


def _flat_values(value: object) -> list:
    """Every scalar inside nested dicts and lists."""
    if isinstance(value, dict):
        return [x for v in value.values() for x in _flat_values(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flat_values(v)]
    return [] if value is None else [value]
