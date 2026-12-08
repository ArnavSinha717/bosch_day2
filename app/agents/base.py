"""Common shape of a LogPulse Day 2 agent.

An agent is a named worker with a role, a fixed set of read-only tools (functions of app.store) and a run()
that takes a context (system, replay cursor, horizon) plus whatever upstream agents produced, and returns a
result: headline, short findings, structured output, evidence references and a trace of every tool call.
Agents never read past the replay cursor (every tool gets `asof`) and never change anything: they only
observe, score and recommend. They run standalone or as nodes of the LangGraph pipeline (pipeline.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Ctx:
    system: str
    asof: int            # replay cursor (epoch seconds); nothing after it is visible to an agent
    horizon: int = 120   # forecast horizon in minutes
    lookback_h: int = 6  # how far back the window reaches when no region is marked
    start: int | None = None  # start of a region marked on the chart (the region ends at asof)

    @property
    def lo(self) -> int:
        return self.start if self.start is not None and self.start < self.asof else self.asof - self.lookback_h * 3600

    def as_dict(self) -> dict:
        return {"system": self.system, "asof": self.asof, "horizon": self.horizon, "lookback_h": self.lookback_h,
                "start": self.start}


@dataclass
class Run:
    """Collects the tool calls of one agent run."""
    agent: str
    trace: list[dict] = field(default_factory=list)
    t0: float = field(default_factory=time.perf_counter)

    def call(self, tool: str, fn: Callable, *args, summary: Callable[[Any], str] | None = None, **kw):
        a = time.perf_counter()
        status, out = "ok", None
        try:
            out = fn(*args, **kw)
        except Exception as e:  # a failing tool is reported in the trace; the agent decides what to do
            status, out = f"error: {e}", None
        self.trace.append({"agent": self.agent, "tool": tool, "args": _args(args, kw),
                           "ms": round((time.perf_counter() - a) * 1000, 1), "status": status,
                           "result": (summary(out) if summary and out is not None else
                                      "no result" if out is None else "ok")})
        return out

    def result(self, name: str, role: str, ctx: Ctx, headline: str, findings: list[str], output: dict,
               evidence: list[dict], status: str = "ok") -> dict:
        return {"agent": self.agent, "name": name, "role": role, "status": status, "inputs": ctx.as_dict(),
                "ms": round((time.perf_counter() - self.t0) * 1000, 1), "headline": headline,
                "findings": findings[:4], "output": output, "evidence": evidence, "trace": self.trace}


def _args(args, kw) -> dict:
    names = ["system", "a1", "a2", "a3", "a4"]
    out = {names[i] if i < len(names) else f"a{i}": v for i, v in enumerate(args)}
    out.update(kw)
    return {k: v for k, v in out.items() if isinstance(v, (int, float, str)) or v is None}
