"""Adzuna Jobs API service and LangChain tool.

The service is separated from the tool so it can be unit-tested with mocked
HTTP responses. The actual application always uses the real Adzuna endpoint.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

import requests
from langchain_core.tools import tool
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from agent.schemas import JobPosting
from utils.config import (
    COUNTRY_CURRENCY,
    SUPPORTED_ADZUNA_COUNTRIES,
    get_settings,
)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class JobsAPIError(RuntimeError):
    """A clear, user-visible jobs API failure."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


class AdzunaClient:
    """Small, typed client around the official Adzuna job-search endpoint."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        timeout: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.timeout = timeout
        self.session = session or self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=2,
            connect=2,
            read=2,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def search(
        self,
        *,
        query: str,
        location: str,
        country: str,
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = None,
    ) -> dict[str, Any]:
        """Call one Adzuna search page and return the raw JSON payload."""
        country = country.lower().strip()
        if country not in SUPPORTED_ADZUNA_COUNTRIES:
            supported = ", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
            raise JobsAPIError(
                f"Adzuna does not support country code '{country}'. Supported: {supported}.",
                "unsupported_country",
            )
        if not self.app_id or not self.app_key:
            raise JobsAPIError(
                "ADZUNA_APP_ID and ADZUNA_APP_KEY are not configured. Add them to "
                ".env to fetch real job postings.",
                "missing_credentials",
            )
        if page < 1:
            raise JobsAPIError("Page must be 1 or greater.", "invalid_request")
        if not 1 <= results_per_page <= 50:
            raise JobsAPIError(
                "Adzuna allows 1-50 results per page.", "invalid_request"
            )

        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": results_per_page,
            "what": query,
            "content-type": "application/json",
            "sort_by": "date",
        }
        if location:
            params["where"] = location
        if max_days_old:
            params["max_days_old"] = max_days_old

        url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
        except requests.Timeout as exc:
            raise JobsAPIError(
                "The Adzuna API timed out. Try again or reduce the date range.",
                "api_timeout",
            ) from exc
        except requests.ConnectionError as exc:
            raise JobsAPIError(
                "Could not connect to the Adzuna API. Check your internet connection.",
                "connection_error",
            ) from exc
        except requests.RequestException as exc:
            raise JobsAPIError(
                f"Adzuna request failed: {type(exc).__name__}.", "request_error"
            ) from exc

        if response.status_code == 429:
            raise JobsAPIError(
                "Adzuna rate limit reached. Wait a minute and try again.",
                "rate_limited",
            )
        if response.status_code in {401, 403}:
            raise JobsAPIError(
                "Adzuna rejected the credentials. Check ADZUNA_APP_ID and ADZUNA_APP_KEY.",
                "authentication_error",
            )
        if response.status_code >= 500:
            raise JobsAPIError(
                f"Adzuna is temporarily unavailable (HTTP {response.status_code}).",
                "server_error",
            )
        if response.status_code >= 400:
            raise JobsAPIError(
                f"Adzuna rejected the search (HTTP {response.status_code}).",
                "bad_request",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise JobsAPIError(
                "Adzuna returned a response that was not valid JSON.",
                "invalid_response",
            ) from exc
        if not isinstance(payload, dict):
            raise JobsAPIError(
                "Adzuna returned an unexpected response shape.", "invalid_response"
            )
        return payload


def _posting_id(result: dict[str, Any]) -> str:
    raw_id = result.get("id")
    if raw_id:
        return str(raw_id)
    basis = f"{result.get('title')}|{result.get('redirect_url')}|{result.get('created')}"
    return "generated-" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def parse_adzuna_results(payload: dict[str, Any], country: str) -> list[JobPosting]:
    """Convert raw Adzuna results into validated ``JobPosting`` objects."""
    postings: list[JobPosting] = []
    currency = COUNTRY_CURRENCY.get(country.lower())
    for result in payload.get("results", []) or []:
        if not isinstance(result, dict):
            continue
        company = result.get("company") or {}
        location = result.get("location") or {}
        category = result.get("category") or {}
        postings.append(
            JobPosting(
                id=_posting_id(result),
                title=str(result.get("title") or "Untitled role"),
                company=str(company.get("display_name") or "Unknown employer"),
                location=str(location.get("display_name") or ""),
                description=str(result.get("description") or "")[:20_000],
                url=str(result.get("redirect_url") or ""),
                created=str(result.get("created")) if result.get("created") else None,
                salary_min=_optional_float(result.get("salary_min")),
                salary_max=_optional_float(result.get("salary_max")),
                salary_period="annual",
                salary_is_predicted=_as_bool(result.get("salary_is_predicted")),
                currency=currency,
                category=str(category.get("label")) if category.get("label") else None,
                contract_type=(
                    str(result.get("contract_type"))
                    if result.get("contract_type")
                    else None
                ),
            )
        )
    return postings


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


@lru_cache(maxsize=1)
def _client_from_settings() -> AdzunaClient:
    settings = get_settings()
    return AdzunaClient(
        app_id=settings.adzuna_app_id,
        app_key=settings.adzuna_app_key,
        timeout=settings.jobs_timeout_seconds,
    )


def run_job_search(
    *,
    query: str,
    location: str,
    country: str,
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int | None = None,
    client: AdzunaClient | None = None,
) -> dict[str, Any]:
    """Search Adzuna and return a JSON-serializable result.

    This function is used by both the LangChain tool and the fetch node, and is
    easy to test with a fake ``AdzunaClient``.
    """
    api = client or _client_from_settings()
    try:
        payload = api.search(
            query=query,
            location=location,
            country=country,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
        )
    except JobsAPIError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "error_code": exc.code,
            "query": query,
            "postings": [],
            "count": 0,
        }

    postings = parse_adzuna_results(payload, country)
    return {
        "ok": True,
        "query": query,
        "page": page,
        "count": len(postings),
        "total_results": payload.get("count"),
        "postings": [posting.model_dump() for posting in postings],
    }


@tool
def search_jobs(
    query: str,
    location: str,
    country: str,
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int | None = 30,
) -> dict[str, Any]:
    """Search live job postings through the official Adzuna jobs API.

    Args:
        query: Job title or search keywords, e.g. "Backend Developer".
        location: City, region or country to search, e.g. "Bangalore".
        country: Two-letter Adzuna country code, e.g. "in" or "us".
        page: Results page number, starting at 1.
        results_per_page: Number of results per page (1-50).
        max_days_old: Only return postings from the last N days.

    Returns:
        A dictionary with ``ok``, ``postings`` and an ``error`` when relevant.
        Every posting is a real Adzuna result; no listings are fabricated.
    """
    return run_job_search(
        query=query,
        location=location,
        country=country,
        page=page,
        results_per_page=results_per_page,
        max_days_old=max_days_old,
    )
