"""The language-model investigator (plan section 5), through the shared client app/llm.py.

Each step is one stateless call: the model gets the compact view of the investigation (counts, categories, times,
node names and line numbers; never raw log text) and answers with one or two tool calls, or `finish`. It only
chooses actions: every fact in the report still comes from the deterministic tools and nodes.

Any failure (no key, call cap reached, timeout, provider error, an answer that is not a valid decision) raises, and
the investigator node hands that step to the rule controller; the trace then says `rule` and why.
"""
from __future__ import annotations

import json

from app import llm
from app.agents.investigation.config import CONFIG
from app.agents.investigation.controller import RuleController
from app.agents.investigation.tools import fmt_t

INSTRUCTIONS = """You lead a root-cause investigation of errors in the {system} supercomputer logs, replayed at \
{replay} (Unix time {asof}). You decide which tool to call next; the tools supply every fact. You never see raw \
log text, only counts, error categories, times (Unix seconds, UTC), node names and line numbers.

Each step, answer with one or two tool calls, or call finish. Give every call a short `reason`.
- Build an evidence graph of a region before judging a root cause.
- If the main incident starts at the edge of the retrieved data, or the transformer alarmed before it, look further \
back with get_historical_data(start, end): take a step about as long as the current span, ending at the current \
region start. Never earlier than {cap} (the {lookback} h look-back cap) and never later than {asof}.
- Run transformer_inference on the region where the main incident starts, and on any earlier region you suspect.
- Stop when the leading candidate has a quiet lead-in, has been checked against the transformer, and further \
look-back adds nothing; or stop when the evidence cannot get better, and say why.
- Never state a fact that is not in the state you are given. Transformer scores are raw scores, not probabilities."""

_SPAN = {"start": {"type": "integer", "description": "Unix seconds (UTC)"},
         "end": {"type": "integer", "description": "Unix seconds (UTC), at most the replay time"}}
_REASON = {"reason": {"type": "string", "description": "one sentence: why this step"}}
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_historical_data",
        "description": "Read log streams and detector anomaly points for a time span. A span that overlaps or "
                       "touches a region already read is merged into it.",
        "parameters": {"type": "object", "properties": {**_SPAN, **_REASON}, "required": ["start", "end", "reason"]}}},
    {"type": "function", "function": {
        "name": "build_evidence_graph",
        "description": "Group a region's error streams into incidents and rank each incident's initiator "
                       "candidates; also finds precursor incidents that ended up to 2 h before the main one.",
        "parameters": {"type": "object", "properties": {"region": {"type": "string", "description": "region id, e.g. R1"},
                                                         **_REASON}, "required": ["region", "reason"]}}},
    {"type": "function", "function": {
        "name": "transformer_inference",
        "description": "The transformer's recorded alarm runs and raw scores for a time span.",
        "parameters": {"type": "object", "properties": {**_SPAN, **_REASON}, "required": ["start", "end", "reason"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End the investigation and list what is still open.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string"},
            "open_questions": {"type": "array", "items": {"type": "string"}}}, "required": ["reason"]}}},
]


class InvalidDecision(Exception):
    """The model answered without a usable tool call."""


class LLMController:
    """Asks the language model for each step. `name` is the provider ('groq' or 'gemini'), shown in the trace."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or CONFIG
        self.name = llm.provider() or "llm"
        self.failure: str | None = None    # after one failure the rest of this investigation goes to the rules

    def messages(self, view: dict) -> list[dict]:
        """The two messages of one stateless step: instructions, then the compact view as JSON."""
        system = INSTRUCTIONS.format(system=view["system"].upper(), replay=fmt_t(view["replay_time"]),
                                     asof=view["replay_time"], cap=view["lookback_cap"],
                                     lookback=self.cfg["max_lookback_h"])
        state = {k: view[k] for k in ("step", "max_steps", "main_region", "regions", "graphs", "transformer",
                                      "candidates", "questions")}
        return [{"role": "system", "content": system},
                {"role": "user", "content": "Investigation state:\n" + json.dumps(state, separators=(",", ":"))}]

    def decide(self, view: dict) -> dict:
        """One step: tool calls or finish, in the controller decision format (controller.py)."""
        if self.failure:
            raise llm.LLMUnavailable(f"not asked again after an earlier failure ({self.failure})")
        try:
            reply = llm.complete(self.messages(view), tools=TOOL_SCHEMAS, timeout_s=self.cfg["llm_timeout_s"])
            self.name = reply["provider"]
            return decision_from_reply(reply)
        except (llm.LLMUnavailable, InvalidDecision) as e:
            self.failure = str(e)[:120]
            raise


def default_controller(cfg: dict | None = None):
    """The language-model controller when a key is set and the call cap allows it, else the rule controller."""
    return LLMController(cfg) if llm.available() else RuleController(cfg)


def decision_from_reply(reply: dict) -> dict:
    """Turn the model's tool calls into a decision. `finish` wins over other calls; at most two calls are kept."""
    calls = reply.get("tool_calls") or []
    if not calls:
        raise InvalidDecision("the model answered without a tool call")
    for call in calls:
        if call["name"] == "finish":
            args = call["arguments"]
            reason = str(args.get("reason") or "finished")
            questions = [str(q) for q in args.get("open_questions") or []]
            return {"finish": {"reason": reason, "open_questions": questions}, "reason": reason}
    chosen = []
    for call in calls[:2]:
        args = dict(call["arguments"])
        args.pop("reason", None)
        chosen.append({"tool": call["name"], "args": args})
    reasons = [str(c["arguments"].get("reason")) for c in calls[:2] if c["arguments"].get("reason")]
    return {"calls": chosen, "reason": " ".join(reasons) or (reply.get("text") or "").strip()[:300]}
