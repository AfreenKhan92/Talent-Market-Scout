"""Shared test fixtures. All API/LLM calls are mocked in tests only."""

from __future__ import annotations

import pytest

from utils.config import get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_posting(
    index: int,
    *,
    title: str = "Data Analyst",
    company: str | None = None,
    location: str = "Bangalore, India",
    salary_min: float | None = 1_200_000,
    salary_max: float | None = 1_600_000,
    currency: str = "INR",
    description: str | None = None,
    remote: bool = False,
) -> dict:
    return {
        "id": f"posting-{index}",
        "title": title,
        "company": company or f"Acme Analytics {index}",
        "location": location,
        "description": description
        or (
            ("Remote role. " if remote else "")
            + "We need Python, SQL, Tableau and strong communication skills. "
            "Build dashboards and work with stakeholders."
        ),
        "url": f"https://example.com/jobs/{index}",
        "created": "2026-12-01T09:00:00Z",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_period": "annual",
        "salary_is_predicted": False,
        "currency": currency,
        "category": "Data",
        "contract_type": "permanent",
        "source": "adzuna",
    }


@pytest.fixture
def data_postings() -> list[dict]:
    salaries = [
        (1_000_000, 1_200_000),
        (1_200_000, 1_400_000),
        (1_400_000, 1_600_000),
        (1_600_000, 1_800_000),
        (1_800_000, 2_000_000),
        (None, None),
    ]
    postings = []
    for index, (low, high) in enumerate(salaries, start=1):
        postings.append(
            make_posting(
                index,
                title="Data Analyst",
                company=f"Acme {index}",
                salary_min=low,
                salary_max=high,
                description=(
                    f"Data Analyst role. Python, SQL, Tableau, communication. "
                    f"Salary INR {low} per annum." if low else
                    "Data Analyst role. Python, SQL, communication. Salary not disclosed."
                ),
            )
        )
    return postings


@pytest.fixture
def backend_postings() -> list[dict]:
    return [
        make_posting(
            index,
            title="Backend Engineer",
            company=f"Backend Co {index}",
            location="Austin, Texas",
            currency="USD",
            salary_min=120_000 + index * 5_000,
            salary_max=150_000 + index * 5_000,
            description=(
                "Backend Engineer. Python, AWS, Docker, PostgreSQL, REST APIs, "
                "communication."
            ),
        )
        for index in range(1, 7)
    ]


class FakeJobsTool:
    """Stand-in for the LangChain tool in graph tests."""

    def __init__(
        self,
        postings: list[dict] | None = None,
        *,
        error: str | None = None,
        error_code: str = "api_error",
    ) -> None:
        self.postings = postings or []
        self.error = error
        self.error_code = error_code
        self.calls: list[dict] = []

    def invoke(self, args: dict) -> dict:
        self.calls.append(dict(args))
        if self.error:
            return {
                "ok": False,
                "error": self.error,
                "error_code": self.error_code,
                "postings": [],
                "count": 0,
            }
        return {
            "ok": True,
            "postings": list(self.postings),
            "count": len(self.postings),
            "query": args.get("query"),
        }
