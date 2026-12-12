"""Tests for deterministic duplicate removal."""

from __future__ import annotations

from services.deduplication import (
    canonical_url,
    deduplicate_postings,
    normalize_employer,
    normalize_location,
    normalize_title,
)


def _posting(**overrides) -> dict:
    posting_id = overrides.get("id", "1")
    base = {
        "id": posting_id,
        "title": "Senior Data Analyst",
        "company": "Acme Technologies Pvt Ltd",
        "location": "Bangalore, India",
        "url": f"https://example.com/jobs/{posting_id}",
    }
    base.update(overrides)
    return base


def test_normalizers_merge_common_variants():
    assert normalize_title("URGENT Senior Data Analyst (Remote)") == "senior data analyst"
    assert normalize_employer("Acme Technologies Pvt. Ltd.") == "acme technologies"
    assert normalize_location("Bangalore, Karnataka") == "bangalore"
    assert canonical_url("https://www.Example.com/jobs/1/?utm_source=x#apply") == (
        "https://example.com/jobs/1"
    )


def test_duplicate_by_url_with_tracking_parameters():
    a = _posting(url="https://example.com/jobs/1?utm_source=a")
    b = _posting(id="2", url="https://www.example.com/jobs/1?utm_source=b")
    result = deduplicate_postings([a, b])
    assert len(result.unique_postings) == 1
    assert result.duplicate_count == 1
    assert result.removed[0]["reason"] == "url"


def test_duplicate_by_title_employer_location():
    a = _posting()
    b = _posting(
        id="2",
        title="Senior Data Analyst (Remote)",
        company="Acme Technologies Private Limited",
        url="https://different.example.org/xyz",
    )
    result = deduplicate_postings([a, b])
    assert len(result.unique_postings) == 1
    assert result.removed[0]["reason"] == "title_employer_location"


def test_duplicate_by_posting_id():
    a = _posting()
    b = _posting(url="https://other.example.com/job/9")
    result = deduplicate_postings([a, b])
    assert len(result.unique_postings) == 1
    assert result.removed[0]["reason"] == "posting_id"


def test_distinct_postings_are_kept():
    a = _posting(id="1", company="Acme")
    b = _posting(id="2", company="Beta", title="Backend Engineer")
    c = _posting(id="3", location="Mumbai, India")
    result = deduplicate_postings([a, b, c])
    assert len(result.unique_postings) == 3
    assert result.duplicate_count == 0
