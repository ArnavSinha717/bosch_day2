"""Investigator controllers. A controller reads the compact view of the investigation (graph.view) and returns one
decision:

    {"calls": [{"tool": "...", "args": {...}}, ...], "reason": "..."}            one or two tool calls, or
    {"finish": {"reason": "...", "open_questions": [...]}, "reason": "..."}      stop

The rule controller (plan section 5) needs no key and is the fallback for every other controller. An LLM
controller (next build) implements the same `name` + `decide(view)` interface.
"""
from __future__ import annotations

from app.agents.investigation.config import CONFIG
from app.agents.investigation.tools import fmt_t, span_text


def call(tool: str, args: dict, reason: str) -> dict:
    return {"calls": [{"tool": tool, "args": args}], "reason": reason}


def finish(reason: str, questions: list[str] | None = None) -> dict:
    return {"finish": {"reason": reason, "open_questions": questions or []}, "reason": reason}


def uncovered(spans: list[tuple[int, int]], lo: int, hi: int) -> tuple[int, int] | None:
    """The first part of [lo, hi] that no queried span covers (None if fully covered)."""
    t = lo
    for a, b in sorted(spans):
        if a > t:
            return t, min(a, hi)
        t = max(t, b)
        if t >= hi:
            return None
    return (t, hi) if t < hi else None


class RuleController:
    """1. build a graph if none exists for the current span; 2. run the transformer on the main incident's region;
    3. look 2 h further back if the main incident starts at the region edge, or a transformer alarm began before it;
    4. otherwise finish."""
    name = "rule"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or CONFIG

    def decide(self, v: dict) -> dict:
        rid = v["main_region"]
        R = v["regions"][rid]
        g = v["graphs"].get(rid)
        if not g or (g["start"], g["end"]) != (R["start"], R["end"]):
            return call("build_evidence_graph", {"region": rid},
                        f"No evidence graph for {rid} ({span_text(R['start'], R['end'])}) yet: build it before judging "
                        "a root cause.")
        main = next((i for i in g["incidents"] if i["main"]), None)
        if main is None:
            return finish("No significant error-level incident overlaps the latest anomaly or is active at the replay "
                          "time.", ["Are the anomalies bursts too small to form an incident?"] if R["anomalies"] else [])
        gap = uncovered([(t["start"], t["end"]) for t in v["transformer"]], R["start"], R["end"])
        if gap:
            return call("transformer_inference", {"start": gap[0], "end": gap[1]},
                        f"Main incident {main['title'].lower()} starts {fmt_t(main['start'])}: check "
                        f"{span_text(*gap)} against the transformer.")
        step_s = int(self.cfg["rule_lookback_h"] * 3600)
        alarms = [r for t in v["transformer"] if t.get("available") for r in t.get("alarm_runs", [])]
        early = [r for r in alarms if r["start"] < main["start"] and r["start"] - R["start"] < step_s]
        why = []
        if main["starts_at_region_edge"]:
            why.append(f"the main incident starts {fmt_t(main['start'])}, within {self.cfg['edge_min']} min of the region "
                       f"start {fmt_t(R['start'])}")
        if early:
            why.append(f"a transformer alarm began {fmt_t(early[0]['start'])}, before the incident")
        if why:
            reason = "; ".join(why).capitalize()
            if R["start"] <= v["lookback_cap"]:
                return finish(f"{reason}, but the {self.cfg['max_lookback_h']} h look-back cap is reached.",
                              [f"Did the incident start before {fmt_t(R['start'])}?"])
            lo = max(v["lookback_cap"], R["start"] - step_s)
            return call("get_historical_data", {"start": lo, "end": R["start"]},
                        f"{reason}: look {self.cfg['rule_lookback_h']} h further back.")
        lead = round((main["start"] - R["start"]) / 60)
        return finish(f"The main incident starts {lead} min after the region start"
                      + (" with a quiet lead-in" if R.get("quiet_lead_in") else "")
                      + " and no transformer alarm began shortly before it: looking further back adds nothing.")
