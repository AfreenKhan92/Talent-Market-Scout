"""Tests for the Adzuna parser and error mapping (mocked responses only)."""

from __future__ import annotations

from unittest.mock import Mock

import requests

from tools.jobs_api import (
    AdzunaClient,
    JobsAPIError,
    parse_adzuna_results,
    run_job_search,
)


class FakeClient:
    def __init__(self, payload=None, error=None):
        self.payload = payload or {}
        self.error = error

    def search(self, **kwargs):
        if self.error:
            raise self.error
        return self.payload


def _payload():
    return {
        "count": 1,
        "results": [
            {
                "id": "123",
                "title": "Data Analyst",
                "company": {"display_name": "Acme"},
                "location": {"display_name": "Bangalore, India"},
                "description": "Python and SQL.",
                "redirect_url": "https://example.com/job/123",
                "created": "2026-12-01T00:00:00Z",
                "salary_min": 1000000,
                "salary_max": 1400000,
                "salary_is_predicted": "0",
                "category": {"label": "Data"},
                "contract_type": "permanent",
            }
        ],
    }


def test_parse_adzuna_results_normalizes_fields():
    postings = parse_adzuna_results(_payload(), "in")
    assert len(postings) == 1
    posting = postings[0]
    assert posting.id == "123"
    assert posting.company == "Acme"
    assert posting.currency == "INR"
    assert posting.salary_min == 1_000_000
    assert posting.salary_is_predicted is False
    assert posting.salary_period == "annual"


def test_run_job_search_returns_real_shape():
    result = run_job_search(
        query="Data Analyst",
        location="Bangalore",
        country="in",
        client=FakeClient(_payload()),
    )
    assert result["ok"] is True
    assert result["count"] == 1
    assert result["postings"][0]["title"] == "Data Analyst"


def test_run_job_search_returns_clear_error():
    result = run_job_search(
        query="Data Analyst",
        location="Bangalore",
        country="in",
        client=FakeClient(error=JobsAPIError("Rate limit reached", "rate_limited")),
    )
    assert result["ok"] is False
    assert result["error_code"] == "rate_limited"
    assert result["postings"] == []


def test_missing_credentials_are_reported():
    client = AdzunaClient("", "")
    result = run_job_search(
        query="Data Analyst",
        location="Bangalore",
        country="in",
        client=client,
    )
    assert result["ok"] is False
    assert result["error_code"] == "missing_credentials"


def test_rate_limit_response_is_mapped():
    response = Mock(status_code=429, json=lambda: {})
    session = Mock()
    session.get.return_value = response
    client = AdzunaClient("id", "key", session=session)
    try:
        client.search(
            query="Data Analyst", location="Bangalore", country="in"
        )
    except JobsAPIError as exc:
        assert exc.code == "rate_limited"
    else:  # pragma: no cover
        raise AssertionError("Expected JobsAPIError")


def test_timeout_is_mapped():
    session = Mock()
    session.get.side_effect = requests.Timeout("slow")
    client = AdzunaClient("id", "key", session=session)
    try:
        client.search(query="Data Analyst", location="Bangalore", country="in")
    except JobsAPIError as exc:
        assert exc.code == "api_timeout"
    else:  # pragma: no cover
        raise AssertionError("Expected JobsAPIError")


def test_unsupported_country_is_reported():
    client = AdzunaClient("id", "key")
    try:
        client.search(query="Data Analyst", location="Tokyo", country="jp")
    except JobsAPIError as exc:
        assert exc.code == "unsupported_country"
    else:  # pragma: no cover
        raise AssertionError("Expected JobsAPIError")
