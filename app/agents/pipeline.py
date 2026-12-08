"""The Day 2 multi-agent workflow as a LangGraph graph.

    START -> correlation -> prediction -> recommendation -> coordinator -> END

Each node is one standalone agent (investigation/, prediction.py, recommendation.py); the graph passes every
agent's result downstream through the shared state, so the Prediction Agent can link risk to the incidents the
Correlation Agent found and the Recommendation Agent can rank root-cause candidates and forecast patterns first.
The coordinator writes the end-to-end brief.

Reads a context (`Ctx`: system, replay cursor, horizon, optional marked region); `run_pipeline` returns the final
graph state (every agent's result, the brief, the step list and a description of the graph), `run_agent` one
agent's result and `catalog` the agents' names, roles and tools.
"""
from __future__ import annotations

import operator
import time
from functools import lru_cache
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

# Build 1: the correlation node is the agentic investigation. It keeps the original Correlation Agent's
# incidents[] / root_cause output for the agents downstream, adds output.report, and falls back to the original
# agent (app/agents/correlation.py) if it raises; the trace records the fallback.
from app.agents import investigation, prediction, recommendation
from app.agents.base import Ctx

AGENTS = {"correlation": investigation, "prediction": prediction, "recommendation": recommendation}
_CHAIN = ("correlation", "prediction", "recommendation", "coordinator")   # the order the nodes run in


class State(TypedDict, total=False):
    ctx: dict
    correlation: dict
    prediction: dict
    recommendation: dict
    brief: dict
    steps: Annotated[list, operator.add]


def _node(name: str) -> Callable[[State], dict]:
    """Graph node running one agent on the shared state and recording it as a step."""
    agent = AGENTS[name]

    def node(state: State) -> dict:
        result = agent.run(Ctx(**state["ctx"]), upstream=state)
        step = {"agent": name, "ms": result["ms"], "status": result["status"], "headline": result["headline"]}
        return {name: result, "steps": [step]}
    node.__name__ = name
    return node


def coordinator(state: State) -> dict:
    """Write the end-to-end brief from the three agents' results."""
    correlation_result = state.get("correlation", {})
    prediction_result = state.get("prediction", {})
    recommendation_result = state.get("recommendation", {})
    forecast = prediction_result.get("output", {})
    actions = recommendation_result.get("output", {}).get("actions") or [None]
    tier = forecast.get("tier") if forecast.get("available") else None
    brief = {"correlate": correlation_result.get("headline"), "predict": prediction_result.get("headline"),
             "recommend": recommendation_result.get("headline"), "tier": tier,
             "probability": forecast.get("probability"), "top_action": actions[0],
             "linked_incidents": forecast.get("linked_incidents", []),
             "chain": [step["agent"] for step in state.get("steps", [])]}
    return {"brief": brief, "steps": [{"agent": "coordinator", "ms": 0.0, "status": "ok", "headline": "brief written"}]}


@lru_cache(maxsize=1)
def graph() -> CompiledStateGraph:
    """The compiled pipeline graph, built once: the agents and the coordinator in a chain."""
    builder = StateGraph(State)
    for name in AGENTS:
        builder.add_node(name, _node(name))
    builder.add_node("coordinator", coordinator)
    builder.add_edge(START, _CHAIN[0])
    for upstream, downstream in zip(_CHAIN, _CHAIN[1:]):
        builder.add_edge(upstream, downstream)
    builder.add_edge(_CHAIN[-1], END)
    return builder.compile()


def _graph_description() -> dict:
    """The graph's nodes and edges as shown in the UI."""
    stops = ["START", *_CHAIN, "END"]
    return {"nodes": list(_CHAIN), "edges": [[source, target] for source, target in zip(stops, stops[1:])],
            "framework": "LangGraph StateGraph"}


def run_pipeline(ctx: Ctx) -> dict:
    """Run every agent and the coordinator in order; returns the final state with timing and the graph's shape."""
    started = time.perf_counter()
    state = graph().invoke({"ctx": ctx.as_dict(), "steps": []})
    state["ms"] = round((time.perf_counter() - started) * 1000, 1)
    state["graph"] = _graph_description()
    return state


def run_agent(name: str, ctx: Ctx) -> dict:
    """Run one agent on its own, with no upstream results."""
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name}")
    return AGENTS[name].run(ctx)


def catalog() -> list[dict]:
    """Id, name, role and tools of every agent."""
    return [{"id": agent_id, "name": agent.NAME, "role": agent.ROLE, "tools": agent.TOOLS}
            for agent_id, agent in AGENTS.items()]
