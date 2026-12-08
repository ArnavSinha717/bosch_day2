"""Turn one raw log line into (label, timestamp, node, template).

BGL and Thunderbird come from the same study (Oliner & Stearley, DSN 2007) and share a line header:

    <label> <unix ts> <date> <node> ...rest

`label` is "-" for normal lines and an alert category (e.g. KERNDTLB, VAPI) for alert lines. The rest differs:

    BGL:  <time> <node> RAS <component> <level> <message>
    TB:   <Mon> <day> <hh:mm:ss> <user@host> <program[pid]>: <message>

A *template* is the message with every token that contains a digit replaced by <*> (ids, counters, IPs,
addresses, node names), runs of <*> collapsed, and the pid dropped from program[pid]. This needs no
per-dataset template list, so the same code works on a log format it has never seen.
"""
from __future__ import annotations

import hashlib
import re

_DIGIT_TOKEN = re.compile(r"[^\s]*\d[^\s]*")
_HEXWORD = re.compile(r"\b(?:0x)?[0-9a-fA-F]{8,}\b")
_STAR_RUN = re.compile(r"<\*>(?:[\s,;:=/\-.]*<\*>)+")
_PID = re.compile(r"\[\d+\]")
_SPACES = re.compile(r"\s+")
MAX_TEMPLATE = 240


_NUMERICISH = re.compile(r"[0-9a-fA-FxX.:,;=+\-()#]+")
_DIGITS = re.compile(r"\d+")


_ALNUM_SEG = re.compile(r"[A-Za-z0-9]+")


def _random_id(seg: str) -> bool:
    """Queue ids, session ids, hashes: several digit runs, or mixed case plus digits (jAECpUxK1, a1b2c3)."""
    if len(_DIGITS.findall(seg)) >= 2:
        return True
    return any(c.isdigit() for c in seg) and any(c.islower() for c in seg) and any(c.isupper() for c in seg)


def _mask(m: re.Match) -> str:
    tok = m.group(0)
    if _NUMERICISH.fullmatch(tok) or "/" in tok or len(tok) > 24:   # numbers, hex, IPs, times, paths, long ids
        return "<*>"
    segs = _ALNUM_SEG.findall(tok)
    if len(segs) == 1 and _random_id(segs[0]):
        return "<*>"
    return _ALNUM_SEG.sub(lambda g: "<*>" if _random_id(g.group(0)) else _DIGITS.sub("<*>", g.group(0)), tok)


def normalize(msg: str) -> str:
    s = _PID.sub("", msg)
    s = _HEXWORD.sub("<*>", s)
    s = _DIGIT_TOKEN.sub(_mask, s)
    s = _STAR_RUN.sub("<*>", s)
    s = _SPACES.sub(" ", s).strip()
    return s[:MAX_TEMPLATE]


def tpl_id(template: str) -> int:
    """Stable signed 64-bit id for a template string (same id on every machine and run)."""
    return int.from_bytes(hashlib.blake2b(template.encode("utf-8", "replace"), digest_size=8).digest(),
                          "little", signed=True)


def parse_bgl(line: str):
    p = line.split(None, 9)
    if len(p) < 9 or not p[1].isdigit():
        return None
    label, ts, node = p[0], int(p[1]), p[3]
    comp, level, msg = p[7], p[8], (p[9] if len(p) > 9 else "")
    return (None if label == "-" else label), ts, node, f"{comp} {level} {normalize(msg)}"


def parse_tb(line: str):
    p = line.split(None, 8)
    if len(p) < 8 or not p[1].isdigit():
        return None
    label, ts, node, rest = p[0], int(p[1]), p[3], (p[8] if len(p) > 8 else "")
    return (None if label == "-" else label), ts, node, normalize(rest)


PARSERS = {"bgl": parse_bgl, "thunderbird": parse_tb}

# Severity read from the template text, so it means the same thing on systems without a level field.
_SEV3 = re.compile(r"\b(fatal|panic|critical|emergency|halt(?:ed|ing)?|kernel oops|machine check)\b", re.I)
_SEV2 = re.compile(r"\b(error|errors|err|fail|failed|failure|failing|exception|abort(?:ed|ing)?|corrupt(?:ed|ion)?|"
                   r"unreachable|refused|denied|timeout|timed out|lost|dead|died|crash(?:ed)?|segfault|"
                   r"severe|invalid|bad|not responding|unavailable)\b", re.I)
_SEV1 = re.compile(r"\b(warn|warning|retry|retrying|unable|cannot|can't|could not|couldn't|missing|"
                   r"degraded|slow|exceeded|full|overflow|reset|restart(?:ed|ing)?|down)\b", re.I)


def lexical_severity(template: str) -> int:
    """0 info, 1 warning-like, 2 error-like, 3 fatal-like."""
    if _SEV3.search(template):
        return 3
    if _SEV2.search(template):
        return 2
    if _SEV1.search(template):
        return 1
    return 0
