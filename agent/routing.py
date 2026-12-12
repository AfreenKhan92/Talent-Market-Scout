"""Conditional routing for the Talent Market Scout graph.

Routing functions are the only place where the graph chooses the next node.
They read state written by the preceding node and are easy to unit test.
"""

from __future__ import annotations

from typing import Literal

from agent.nodes import MAX_BROADEN_RETRIES, MAX_CLARIFICATION_ROUNDS
from agent.state import ScoutState


def route_after_clarity(
    state: ScoutState,
) -> Literal["clarify_request", "create_search_plan"]:
    """Pause for clarification, or move on to planning.

    A maximum of two clarification rounds prevents an endless loop; after that
    the search proceeds with a documented limitation.
    """
    if state.get("needs_clarification") and (
        state.get("clarification_rounds") or 0
    ) < MAX_CLARIFICATION_ROUNDS:
        return "clarify_request"
    return "create_search_plan"


def route_after_posting_count(
    state: ScoutState,
) -> Literal["broaden_search", "analyze_market"]:
    """Broaden only when the relevant sample is short and retries remain."""
    if state.get("api_unavailable"):
        return "analyze_market"
    count = state.get("relevant_unique_count") or 0
    target = state.get("target_posting_count") or 30
    if count >= target:
        return "analyze_market"
    if (state.get("retry_count") or 0) >= MAX_BROADEN_RETRIES:
        return "analyze_market"
    return "broaden_search"
