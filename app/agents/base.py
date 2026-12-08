"""Common shape of a LogPulse Day 2 agent.

An agent is a named worker with a role, a fixed set of read-only tools (functions of app.store) and a run()
that takes a context (system, replay cursor, horizon) plus whatever upstream agents produced, and returns a
result: headline, short findings, structured output, evidence references and a trace of every tool call.
Agents never read past the replay cursor (every tool gets `asof`) and never change anything: they only
observe, score and recommend. They run standalone or as nodes of the LangGraph pipeline (pipeline.py).

This module holds the context (`Ctx`) and the per-run trace recorder (`Run`) that builds the result dict.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

SECONDS_PER_HOUR = 3600
MAX_FINDINGS = 4   # findings are a short summary; the details live in the structured output


@dataclass
class Ctx:
    """What an agent may look at: one system, up to the replay cursor, from a marked region or a fixed lookback."""
    system: str
    asof: int            # replay cursor (epoch seconds); nothing after it is visible to an agent
    horizon: int = 120   # forecast horizon in minutes; the agents route's default
    lookback_h: int = 6  # how far back the window reaches when no region is marked; the dashboard's default window
    start: int | None = None  # start of a region marked on the chart (the region ends at asof)

    @property
    def lo(self) -> int:
        """Start of the window: the marked region's start if it is before the cursor, else `lookback_h` before it."""
        if self.start is not None and self.start < self.asof:
            return self.start
        return self.asof - self.lookback_h * SECONDS_PER_HOUR

    def as_dict(self) -> dict:
        """The context as plain fields, as recorded in a result's `inputs` and passed between pipeline nodes."""
        return {"system": self.system, "asof": self.asof, "horizon": self.horizon, "lookback_h": self.lookback_h,
                "start": self.start}


@dataclass
class Run:
    """Collects the tool calls of one agent run."""
    agent: str
    trace: list[dict] = field(default_factory=list)
    t0: float = field(default_factory=time.perf_counter)

    def call(self, tool: str, fn: Callable, *args, summary: Callable[[Any], str] | None = None, **kw) -> Any:
        """Call one tool, record it in the trace and return its result (None if it failed)."""
        started = time.perf_counter()
        status, result = "ok", None
        try:
            result = fn(*args, **kw)
        except Exception as error:  # a failing tool is reported in the trace; the agent decides what to do
            status = f"error: {error}"
        recorded_args = _args(args, kw)
        elapsed_ms = _ms_since(started)
        self.trace.append({"agent": self.agent, "tool": tool, "args": recorded_args, "ms": elapsed_ms,
                           "status": status, "result": _result_text(result, summary)})
        return result

    def result(self, name: str, role: str, ctx: Ctx, headline: str, findings: list[str], output: dict,
               evidence: list[dict], status: str = "ok") -> dict:
        """The agent's result: who it is, what it was given, what it found and the trace of its tool calls."""
        return {"agent": self.agent, "name": name, "role": role, "status": status, "inputs": ctx.as_dict(),
                "ms": _ms_since(self.t0), "headline": headline,
                "findings": findings[:MAX_FINDINGS], "output": output, "evidence": evidence, "trace": self.trace}


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _result_text(result: Any, summary: Callable[[Any], str] | None) -> str:
    """One line for the trace: the tool's own summary of its result, or whether there was one."""
    if result is None:
        return "no result"
    if summary:
        return summary(result)
    return "ok"


def _args(args: tuple, kw: dict) -> dict:
    """The scalar arguments of a tool call, named for the trace: the first positional one is system, then a1, a2..."""
    named = {("system" if i == 0 else f"a{i}"): value for i, value in enumerate(args)}
    named.update(kw)
    # arrays, frames and callables would bloat the trace and are not JSON
    return {name: value for name, value in named.items() if isinstance(value, (int, float, str)) or value is None}
