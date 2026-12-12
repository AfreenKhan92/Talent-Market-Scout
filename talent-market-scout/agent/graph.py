"""The LangGraph StateGraph for Talent Market Scout.

Workflow:

    START -> intake_request -> check_clarity
                                  | (ambiguous)          | (clear)
                           clarify_request          create_search_plan
                                  | (interrupt/resume)        |
                                  +----> check_clarity        v
                                                       fetch_job_postings
                                                              |
                                                       check_posting_count
                                                         |            |
                                                  broaden_search   analyze_market
                                                         |            |
                                                         +-> fetch    generate_market_brief
                                                                           |
                                                                          END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

import agent.schemas as schemas
from agent import nodes
from agent.routing import route_after_clarity, route_after_posting_count
from agent.state import ScoutState


def create_memory_saver() -> MemorySaver:
    """MemorySaver that explicitly allows the project's Pydantic state models.

    LangGraph can serialize Pydantic objects, but recent versions warn unless
    the types are registered. Registering them keeps checkpoints stable across
    clarification pauses.
    """
    allowed = [
        (schemas.__name__, name)
        for name, value in vars(schemas).items()
        if isinstance(value, type) and issubclass(value, BaseModel)
    ]
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=allowed)
    )


def build_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the graph.

    A single MemorySaver is passed in by Streamlit so that a clarification
    pause survives a Streamlit rerun. Tests pass their own checkpointer.
    """
    builder = StateGraph(ScoutState)

    builder.add_node("intake_request", nodes.intake_request)
    builder.add_node("check_clarity", nodes.check_clarity)
    builder.add_node("clarify_request", nodes.clarify_request)
    builder.add_node("create_search_plan", nodes.create_search_plan)
    builder.add_node("fetch_job_postings", nodes.fetch_job_postings)
    builder.add_node("check_posting_count", nodes.check_posting_count)
    builder.add_node("broaden_search", nodes.broaden_search)
    builder.add_node("analyze_market", nodes.analyze_market_node)
    builder.add_node("generate_market_brief", nodes.generate_brief_node)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {
            "clarify_request": "clarify_request",
            "create_search_plan": "create_search_plan",
        },
    )
    builder.add_edge("clarify_request", "check_clarity")
    builder.add_edge("create_search_plan", "fetch_job_postings")
    builder.add_edge("fetch_job_postings", "check_posting_count")
    builder.add_conditional_edges(
        "check_posting_count",
        route_after_posting_count,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )
    builder.add_edge("broaden_search", "fetch_job_postings")
    builder.add_edge("analyze_market", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)

    return builder.compile(checkpointer=checkpointer or create_memory_saver())


# Labels shown in the Streamlit processing panel.
NODE_PROGRESS: dict[str, str] = {
    "intake_request": "Understanding hiring request",
    "check_clarity": "Checking request clarity",
    "clarify_request": "Waiting for your answers",
    "create_search_plan": "Creating search strategy",
    "fetch_job_postings": "Fetching job postings",
    "check_posting_count": "Checking sample size",
    "broaden_search": "Broadening search",
    "analyze_market": "Analysing market data",
    "generate_market_brief": "Generating report",
}
