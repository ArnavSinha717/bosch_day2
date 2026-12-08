"""Advisor Agent: answers questions about the current replay moment from what the other agents already produced.

The Advisor works nothing out for itself. It reads one case file per (system, replay time, horizon, region) built
from the batch pipeline's results (casefile.py), retrieves a few reference passages (index.py, search.py), and
writes an answer in which every sentence cites the evidence IDs it rests on. A plain-code checker (checker.py)
verifies every answer before it is shown. The question-answering flow is its own LangGraph graph (graph.py).
"""
from __future__ import annotations

NAME = "Advisor Agent"
ROLE = ("Answers questions about the current replay moment in plain language, citing the evidence the other agents "
        "produced; every answer is checked against that evidence, and nothing is executed")
TOOLS = ["get_case", "compare_to_normal", "similar_incidents", "search_logs", "retrieve"]


def catalog_entry() -> dict:
    """The Advisor's row in the agents catalog."""
    return {"id": "advisor", "name": NAME, "role": ROLE, "tools": TOOLS}
