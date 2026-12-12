"""End-to-end graph tests: routing, real interrupt/resume, retries, errors."""

from __future__ import annotations

from langgraph.types import Command

import agent.nodes as nodes
from agent.graph import build_graph, create_memory_saver
from agent.routing import route_after_clarity, route_after_posting_count
from agent.schemas import MarketBrief
from agent.state import create_initial_state, graph_config
from tests.conftest import FakeJobsTool


def _graph():
    return build_graph(create_memory_saver())


def test_clear_request_skips_clarification(data_postings, monkeypatch):
    fake = FakeJobsTool(data_postings)
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("clear-thread")

    result = graph.invoke(
        create_initial_state(
            role="Data Analyst",
            location="Bangalore, India",
            target_posting_count=5,
        ),
        config,
    )
    assert "__interrupt__" not in result
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["clarification_rounds"] == 0
    assert fake.calls, "The graph should have called the jobs tool."
    brief = snapshot.values["market_brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.demand.total_postings == 6
    assert brief.compensation.median == 1_500_000
    assert brief.generation_method == "deterministic_fallback"
    assert brief.hiring_outlook in {"Favourable", "Competitive", "Hard to fill"}


def test_ambiguous_request_interrupts_and_resumes_same_thread(backend_postings, monkeypatch):
    fake = FakeJobsTool(backend_postings)
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("ambiguous-thread")

    result = graph.invoke(
        create_initial_state(
            role="Engineer",
            location="Texas",
            target_posting_count=5,
        ),
        config,
    )
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "clarification_required"
    assert 1 <= len(payload["questions"]) <= 3
    assert fake.calls == []

    snapshot = graph.get_state(config)
    assert snapshot.next == ("clarify_request",)
    assert snapshot.values["role"] == "Engineer"

    graph.invoke(
        Command(
            resume={
                "role": "Backend Engineer",
                "location": "Austin, Texas",
            }
        ),
        config,
    )
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["role"] == "Backend Engineer"
    assert snapshot.values["location"] == "Austin, Texas"
    assert snapshot.values["clarification_rounds"] == 1
    assert snapshot.values["clarification_answers"]["role"] == "Backend Engineer"
    assert len(snapshot.values["unique_postings"]) == 6
    brief = snapshot.values["market_brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.role == "Backend Engineer"
    assert fake.calls and fake.calls[0]["country"] == "us"

    # A different thread must have an independent checkpoint.
    other_config = graph_config("other-thread")
    graph.invoke(
        create_initial_state(role="Engineer", location="Texas", target_posting_count=5),
        other_config,
    )
    assert graph.get_state(other_config).next == ("clarify_request",)


def test_incomplete_answers_are_rechecked_then_limited(data_postings, monkeypatch):
    fake = FakeJobsTool(data_postings)
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("incomplete-thread")

    graph.invoke(
        create_initial_state(role="Engineer", location="Texas", target_posting_count=5),
        config,
    )
    # Blank answers: the graph should ask once more, then proceed after two rounds.
    graph.invoke(Command(resume={"role": "", "location": ""}), config)
    assert graph.get_state(config).next == ("clarify_request",)
    graph.invoke(Command(resume={"role": "", "location": ""}), config)
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["clarification_rounds"] == 2
    assert isinstance(snapshot.values["market_brief"], MarketBrief)


def test_search_broadening_stops_after_two_retries(data_postings, monkeypatch):
    one_posting = [data_postings[0]]
    fake = FakeJobsTool(one_posting)
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("broaden-thread")

    graph.invoke(
        create_initial_state(
            role="Data Analyst",
            location="Bangalore, India",
            target_posting_count=30,
        ),
        config,
    )
    snapshot = graph.get_state(config)
    assert snapshot.values["retry_count"] == 2
    assert snapshot.values["fetched_attempts"] == 3
    assert snapshot.values["analysis_results"].analyzed_postings == 1
    limitations = snapshot.values["market_brief"].data_limitations
    assert any("below target" in item for item in limitations)
    assert any("maximum of two retries" in item for item in limitations)


def test_empty_api_responses_are_handled(monkeypatch):
    fake = FakeJobsTool([])
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("empty-thread")

    graph.invoke(
        create_initial_state(role="Data Analyst", location="Bangalore, India", target_posting_count=5),
        config,
    )
    snapshot = graph.get_state(config)
    assert snapshot.values["retry_count"] == 2
    assert snapshot.values["analysis_results"].analyzed_postings == 0
    brief = snapshot.values["market_brief"]
    assert brief.demand.total_postings == 0
    assert any("No relevant live postings" in item for item in brief.data_limitations)


def test_jobs_api_unavailable_skips_broadening(monkeypatch):
    fake = FakeJobsTool(
        error="ADZUNA_APP_ID and ADZUNA_APP_KEY are not configured.",
        error_code="missing_credentials",
    )
    monkeypatch.setattr(nodes, "search_jobs", fake)
    graph = _graph()
    config = graph_config("api-error-thread")

    graph.invoke(
        create_initial_state(role="Data Analyst", location="Bangalore, India", target_posting_count=5),
        config,
    )
    snapshot = graph.get_state(config)
    assert snapshot.values["api_unavailable"] is True
    assert snapshot.values["retry_count"] == 0
    assert snapshot.values["errors"]
    brief = snapshot.values["market_brief"]
    assert any("API" in item for item in brief.data_limitations)


def test_routing_rules_are_explicit():
    assert route_after_clarity(
        {"needs_clarification": True, "clarification_rounds": 0}
    ) == "clarify_request"
    assert route_after_clarity(
        {"needs_clarification": True, "clarification_rounds": 2}
    ) == "create_search_plan"
    assert route_after_clarity({"needs_clarification": False}) == "create_search_plan"

    assert route_after_posting_count(
        {
            "relevant_unique_count": 3,
            "target_posting_count": 30,
            "retry_count": 0,
            "api_unavailable": False,
        }
    ) == "broaden_search"
    assert route_after_posting_count(
        {
            "relevant_unique_count": 3,
            "target_posting_count": 30,
            "retry_count": 2,
            "api_unavailable": False,
        }
    ) == "analyze_market"
    assert route_after_posting_count(
        {
            "relevant_unique_count": 3,
            "target_posting_count": 30,
            "retry_count": 0,
            "api_unavailable": True,
        }
    ) == "analyze_market"
