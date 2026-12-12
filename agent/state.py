"""Typed state for the Talent Market Scout LangGraph.

The state is intentionally flat and explicit: every node receives the whole
state and returns only the keys it owns. List fields that accumulate across
retries use LangGraph reducers (``operator.add``).
"""

from __future__ import annotations

import uuid
from operator import add
from typing import Annotated, TypedDict

from agent.schemas import (
    ClarificationQuestion,
    MarketAnalysis,
    MarketBrief,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    """Shared graph state.

    User inputs
    -----------
    role, location, seniority, work_mode, currency, date_range

    Clarification (human-in-the-loop)
    ---------------------------------
    clarification_questions: questions currently shown in the UI
    clarification_answers:   field -> answer, merged after resume
    clarification_rounds:    number of completed clarification pauses
    needs_clarification:     set by check_clarity, read by routing
    clarity_reasons:         why the request was considered unclear

    Planning and fetching
    ---------------------
    search_plan:          validated SearchPlan with Adzuna queries
    raw_postings:         every posting returned by the API (append reducer)
    unique_postings:      deduplicated postings (replaced each fetch)
    retry_count:          number of broadening attempts (max 2)
    target_posting_count: desired sample size
    duplicate_count:      duplicates removed across all fetches
    fetched_attempts:     number of fetch-node executions
    api_unavailable:      true when the jobs API could not be reached

    Analysis and output
    -------------------
    analysis_results: calculated, deterministic metrics
    market_brief:     validated final MarketBrief
    errors:           user-visible errors (append reducer)
    run_notes:        audit trail / methodology notes (append reducer)
    """

    # User input
    role: str
    location: str
    seniority: str | None
    work_mode: str | None
    currency: str | None
    date_range: int | None

    # Clarification
    clarification_questions: list[ClarificationQuestion]
    clarification_answers: dict[str, str]
    clarification_rounds: int
    needs_clarification: bool
    clarity_reasons: list[str]

    # Planning / fetching
    search_plan: SearchPlan | None
    raw_postings: Annotated[list[dict], add]
    unique_postings: list[dict]
    retry_count: int
    target_posting_count: int
    duplicate_count: int
    fetched_attempts: int
    api_unavailable: bool
    relevant_unique_count: int
    posting_count_sufficient: bool

    # Results
    analysis_results: MarketAnalysis | None
    market_brief: MarketBrief | None
    errors: Annotated[list[str], add]
    run_notes: Annotated[list[str], add]


def create_initial_state(
    *,
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    date_range: int | None = None,
    target_posting_count: int = 30,
) -> ScoutState:
    """Build the initial state for a new graph execution.

    ``thread_id`` is not part of the graph state; it lives in the LangGraph
    config and is stable for the lifetime of one report run.
    """
    return {
        "role": role.strip(),
        "location": location.strip(),
        "seniority": seniority or None,
        "work_mode": work_mode or None,
        "currency": currency or None,
        "date_range": date_range,
        "clarification_questions": [],
        "clarification_answers": {},
        "clarification_rounds": 0,
        "needs_clarification": False,
        "clarity_reasons": [],
        "search_plan": None,
        "raw_postings": [],
        "unique_postings": [],
        "retry_count": 0,
        "target_posting_count": target_posting_count,
        "duplicate_count": 0,
        "fetched_attempts": 0,
        "api_unavailable": False,
        "relevant_unique_count": 0,
        "posting_count_sufficient": False,
        "analysis_results": None,
        "market_brief": None,
        "errors": [],
        "run_notes": [],
    }


def make_thread_id() -> str:
    """Create a unique, stable thread id for one report execution."""
    return f"scout-{uuid.uuid4().hex}"


def graph_config(thread_id: str) -> dict:
    """LangGraph config. The same thread_id is reused for clarification."""
    return {"configurable": {"thread_id": thread_id}}
