"""Tests for salary parsing, normalization and deterministic statistics."""

from __future__ import annotations

import pytest

from services.salary import (
    FX_TO_USD,
    SalaryEntry,
    annualize,
    build_salary_entries,
    convert_currency,
    median,
    parse_salary_text,
    percentile,
    summarize_salaries,
)


def test_annualize_periods():
    assert annualize(100_000, "annual") == 100_000
    assert annualize(5_000, "monthly") == 60_000
    assert annualize(50, "hourly") == 104_000
    assert annualize(400, "daily") == 104_000


def test_percentile_linear_interpolation():
    values = [10, 20, 30, 40]
    assert median(values) == 25
    assert percentile(values, 0.25) == 17.5
    assert percentile(values, 0.75) == 32.5
    assert percentile([], 0.5) is None
    assert percentile([42], 0.9) == 42
    with pytest.raises(ValueError):
        percentile([1, 2], 1.5)


def test_currency_conversion_known_and_unknown():
    converted = convert_currency(100_000, "INR", "USD")
    assert converted == pytest.approx(100_000 * FX_TO_USD["INR"])
    assert convert_currency(100, "JPY", "USD") is None


def test_parse_annual_range_from_description():
    parsed = parse_salary_text("Salary: $60,000 - $80,000 per year plus benefits.")
    assert parsed is not None
    assert parsed.amount == 70_000
    assert parsed.currency == "USD"
    assert parsed.period == "annual"


def test_parse_indian_lpa():
    parsed = parse_salary_text("Compensation: INR 8-12 LPA depending on experience.")
    assert parsed is not None
    assert parsed.amount == 1_000_000
    assert parsed.currency == "INR"
    assert parsed.period == "annual"


def test_parse_daily_rate():
    parsed = parse_salary_text("Contract rate: £500 per day.")
    assert parsed is not None
    assert parsed.amount == 500
    assert parsed.period == "daily"
    assert parsed.currency == "GBP"


def test_parse_requires_period_or_lpa():
    # A bare number that is not a salary must not be treated as one.
    assert parse_salary_text("We have 5000 customers and 10 years of history.") is None
    assert parse_salary_text("") is None


def test_build_entries_excludes_missing_predicted_and_unknown_currency():
    postings = [
        {
            "id": "a",
            "salary_min": 100_000,
            "salary_max": 120_000,
            "salary_period": "annual",
            "salary_is_predicted": False,
            "currency": "USD",
            "description": "",
        },
        {
            "id": "b",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
            "currency": "USD",
            "description": "No salary here.",
        },
        {
            "id": "c",
            "salary_min": 90_000,
            "salary_max": None,
            "salary_is_predicted": True,
            "currency": "USD",
            "description": "",
        },
        {
            "id": "d",
            "salary_min": 5_000_000,
            "salary_max": None,
            "salary_period": "annual",
            "salary_is_predicted": False,
            "currency": "JPY",
            "description": "",
        },
    ]
    entries, exclusions, notes = build_salary_entries(postings, "USD")
    assert [entry.posting_id for entry in entries] == ["a"]
    assert entries[0].amount == 110_000
    assert exclusions["missing"] == 1
    assert exclusions["predicted"] == 1
    assert exclusions["currency"] == 1
    assert isinstance(notes, list)


def test_build_entries_parses_description_when_api_salary_missing():
    postings = [
        {
            "id": "x",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
            "currency": "USD",
            "description": "Compensation is $50,000 - $70,000 per year.",
            "salary_period": "annual",
        }
    ]
    entries, exclusions, _ = build_salary_entries(postings, "USD")
    assert len(entries) == 1
    assert entries[0].amount == 60_000
    assert exclusions["missing"] == 0


def test_summarize_salaries_calculates_disclosure_and_percentiles():
    entries = [
        SalaryEntry(posting_id=str(value), amount=float(value), currency="USD")
        for value in (10, 20, 30, 40)
    ]
    summary = summarize_salaries(
        entries,
        target_currency="USD",
        total_postings=8,
        exclusions={"missing": 4, "predicted": 0, "currency": 0, "unparseable": 0},
    )
    assert summary.sample_size == 4
    assert summary.disclosure_rate == 0.5
    assert summary.median == 25
    assert summary.p25 == 17.5
    assert summary.p75 == 32.5
    assert summary.excluded_missing == 4
    assert summary.histogram


def test_no_salary_sample_is_not_imputed():
    summary = summarize_salaries(
        [],
        target_currency="INR",
        total_postings=10,
        exclusions={"missing": 10, "predicted": 0, "currency": 0, "unparseable": 0},
    )
    assert summary.median is None
    assert summary.p25 is None
    assert summary.p75 is None
    assert summary.disclosure_rate == 0.0
    assert any("No usable" in note for note in summary.notes)
