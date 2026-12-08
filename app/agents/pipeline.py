"""The Day 2 multi-agent workflow as a LangGraph graph.

    START -> correlation -> prediction -> recommendation -> coordinator -> END

Each node is one standalone agent (correlation.py, prediction.py, recommendation.py); the graph passes every
agent's result downstream through the shared state, so the Prediction Agent can link risk to the incidents the
Correlation Agent found and the Recommendation Agent can rank root-cause candidates and forecast patterns first.
The coordinator writes the end-to-end brief. No LLM is involved here (deterministic tools and rules); the
natural-language Advisor is a separate graph built on top of these agents (next build).
"""
from __future__ import annotations

import operator
import time
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import correlation, prediction, recommendation
from app.agents.base import Ctx

AGENTS = {"correlation": correlation, "prediction": prediction, "recommendation": recommendation}


class State(TypedDict, total=False):
    ctx: dict
    correlation: dict
    prediction: dict
    recommendation: dict
    brief: dict
    steps: Annotated[list, operator.add]


def _node(name: str):
    mod = AGENTS[name]

    def node(state: State) -> dict:
        res = mod.run(Ctx(**state["ctx"]), upstream=state)
        return {name: res, "steps": [{"agent": name, "ms": res["ms"], "status": res["status"], "headline": res["headline"]}]}
    node.__name__ = name
    return node


def coordinator(state: State) -> dict:
    c, p, r = state.get("correlation", {}), state.get("prediction", {}), state.get("recommendation", {})
    po = p.get("output", {})
    top = (r.get("output", {}).get("actions") or [None])[0]
    brief = {"correlate": c.get("headline"), "predict": p.get("headline"), "recommend": r.get("headline"),
             "tier": po.get("tier") if po.get("available") else None, "probability": po.get("probability"),
             "top_action": top, "linked_incidents": po.get("linked_incidents", []),
             "chain": [s["agent"] for s in state.get("steps", [])]}
    return {"brief": brief, "steps": [{"agent": "coordinator", "ms": 0.0, "status": "ok", "headline": "brief written"}]}


@lru_cache(maxsize=1)
def graph():
    g = StateGraph(State)
    for name in AGENTS:
        g.add_node(name, _node(name))
    g.add_node("coordinator", coordinator)
    g.add_edge(START, "correlation")
    g.add_edge("correlation", "prediction")
    g.add_edge("prediction", "recommendation")
    g.add_edge("recommendation", "coordinator")
    g.add_edge("coordinator", END)
    return g.compile()


def run_pipeline(ctx: Ctx) -> dict:
    t0 = time.perf_counter()
    out = graph().invoke({"ctx": ctx.as_dict(), "steps": []})
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    out["graph"] = {"nodes": ["correlation", "prediction", "recommendation", "coordinator"],
                    "edges": [["START", "correlation"], ["correlation", "prediction"], ["prediction", "recommendation"],
                              ["recommendation", "coordinator"], ["coordinator", "END"]],
                    "framework": "LangGraph StateGraph"}
    return out


def run_agent(name: str, ctx: Ctx) -> dict:
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name}")
    return AGENTS[name].run(ctx)


def catalog() -> list[dict]:
    return [{"id": k, "name": m.NAME, "role": m.ROLE, "tools": m.TOOLS} for k, m in AGENTS.items()]


# Build 1: the correlation node runs the agentic investigation (app/agents/investigation). Its output keeps the
# original incidents[] / root_cause shape for the Prediction and Recommendation agents and adds output.report; if
# the investigation raises, the original Correlation Agent answers and the trace records the fallback.
from app.agents import investigation as _investigation  # noqa: E402

AGENTS["correlation"] = _investigation
