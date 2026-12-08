"""Investigator controllers. A controller reads the compact view of the investigation (graph.view) and returns one
decision:

    {"calls": [{"tool": "...", "args": {...}}, ...], "reason": "..."}            one or two tool calls, or
    {"finish": {"reason": "...", "open_questions": [...]}, "reason": "..."}      stop

The rule controller (plan section 5) needs no key and is the fallback for every other controller. An LLM
controller (llm_controller.py) implements the same `name` + `decide(view)` interface.
"""
from __future__ import annotations

from app.agents.investigation.config import CONFIG
from app.agents.investigation.tools import fmt_t, span_text


def call(tool: str, args: dict, reason: str) -> dict:
    """A decision that runs one tool with the given arguments."""
    return {"calls": [{"tool": tool, "args": args}], "reason": reason}


def finish(reason: str, questions: list[str] | None = None) -> dict:
    """A decision that ends the investigation, with the questions it leaves open."""
    return {"finish": {"reason": reason, "open_questions": questions or []}, "reason": reason}


def uncovered(spans: list[tuple[int, int]], lo: int, hi: int) -> tuple[int, int] | None:
    """The first part of [lo, hi] that no queried span covers (None if fully covered)."""
    covered_to = lo
    for span_start, span_end in sorted(spans):
        if span_start > covered_to:
            return covered_to, min(span_start, hi)
        covered_to = max(covered_to, span_end)
        if covered_to >= hi:
            return None
    return (covered_to, hi) if covered_to < hi else None


def _main_incident(graph: dict) -> dict | None:
    """The incident the graph marked as main, if any."""
    return next((incident for incident in graph["incidents"] if incident["main"]), None)


def _alarm_runs_seen(view: dict) -> list[dict]:
    """Every transformer alarm run of the transformer results that had recorded scores, in query order."""
    runs = []
    for result in view["transformer"]:
        if result.get("available"):
            runs.extend(result.get("alarm_runs", []))
    return runs


class RuleController:
    """1. build a graph if none exists for the current span; 2. run the transformer on the main incident's region;
    3. look 2 h further back if the main incident starts at the region edge, or a transformer alarm began before it;
    4. otherwise finish."""
    name = "rule"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or CONFIG

    def decide(self, view: dict) -> dict:
        """The next step for this view of the investigation: one tool call, or finish."""
        region_id = view["main_region"]
        region = view["regions"][region_id]
        graph = view["graphs"].get(region_id)
        if not graph or (graph["start"], graph["end"]) != (region["start"], region["end"]):
            return call("build_evidence_graph", {"region": region_id},
                        f"No evidence graph for {region_id} ({span_text(region['start'], region['end'])}) yet: "
                        "build it before judging a root cause.")
        main = _main_incident(graph)
        if main is None:
            questions = ["Are the anomalies bursts too small to form an incident?"] if region["anomalies"] else []
            return finish("No significant error-level incident overlaps the latest anomaly or is active at the replay "
                          "time.", questions)
        queried = [(result["start"], result["end"]) for result in view["transformer"]]
        gap = uncovered(queried, region["start"], region["end"])
        if gap:
            return call("transformer_inference", {"start": gap[0], "end": gap[1]},
                        f"Main incident {main['title'].lower()} starts {fmt_t(main['start'])}: check "
                        f"{span_text(*gap)} against the transformer.")
        reasons = self._reasons_to_look_back(view, region, main)
        if reasons:
            return self._look_back(view, region, "; ".join(reasons).capitalize())
        return self._finish_nothing_earlier(region, main)

    def _step_s(self) -> int:
        """How far one look-back step reaches, in seconds."""
        return int(self.cfg["rule_lookback_h"] * 3600)

    def _reasons_to_look_back(self, view: dict, region: dict, main: dict) -> list[str]:
        """Why the incident may have begun before the region: it starts at the edge, or an alarm came before it."""
        step_s = self._step_s()
        early = [run for run in _alarm_runs_seen(view)
                 if run["start"] < main["start"] and run["start"] - region["start"] < step_s]
        reasons = []
        if main["starts_at_region_edge"]:
            reasons.append(f"the main incident starts {fmt_t(main['start'])}, within {self.cfg['edge_min']} min of "
                           f"the region start {fmt_t(region['start'])}")
        if early:
            reasons.append(f"a transformer alarm began {fmt_t(early[0]['start'])}, before the incident")
        return reasons

    def _look_back(self, view: dict, region: dict, reason: str) -> dict:
        """Read one step further back than the region, or finish if the look-back cap is already reached."""
        if region["start"] <= view["lookback_cap"]:
            return finish(f"{reason}, but the {self.cfg['max_lookback_h']} h look-back cap is reached.",
                          [f"Did the incident start before {fmt_t(region['start'])}?"])
        start = max(view["lookback_cap"], region["start"] - self._step_s())
        return call("get_historical_data", {"start": start, "end": region["start"]},
                    f"{reason}: look {self.cfg['rule_lookback_h']} h further back.")

    @staticmethod
    def _finish_nothing_earlier(region: dict, main: dict) -> dict:
        """Finish: the incident starts well inside the region and no alarm points to an earlier start."""
        lead_min = round((main["start"] - region["start"]) / 60)
        lead_in = " with a quiet lead-in" if region.get("quiet_lead_in") else ""
        return finish(f"The main incident starts {lead_min} min after the region start{lead_in}"
                      " and no transformer alarm began shortly before it: looking further back adds nothing.")
