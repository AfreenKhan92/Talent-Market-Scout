"""Tests for market analysis, confidence rules and batching."""

from __future__ import annotations

import re

from agent.schemas import PostingSkills, SkillBatchResult
from services.analysis import (
    CONFIDENCE_THRESHOLDS,
    _llm_skill_evidence,
    analyze_market,
    assign_confidence,
    derive_outlook,
    filter_relevant_postings,
)
from services.skill_normalizer import (
    extract_skills_deterministic,
    merge_skill_evidence,
    normalize_skill,
    skills_from_flat_list,
)
from tests.conftest import make_posting


def test_skill_alias_normalization_and_dedup():
    assert normalize_skill("JS") == "JavaScript"
    assert normalize_skill("react.js") == "React"
    assert normalize_skill("Amazon Web Services") == "AWS"
    assert normalize_skill("postgres") == "PostgreSQL"
    assert normalize_skill("team player") == "Collaboration"

    # Multiple spellings in one posting must count once.
    per_posting = {
        "p1": skills_from_flat_list(["JS", "JavaScript", "React.js", "React"]),
        "p2": skills_from_flat_list(["JavaScript", "SQL"]),
    }
    evidence = merge_skill_evidence(per_posting)
    by_skill = {item.skill: item for item in evidence}
    assert by_skill["JavaScript"].posting_count == 2
    assert by_skill["React"].posting_count == 1
    assert by_skill["JavaScript"].posting_ids == ["p1", "p2"]


def test_deterministic_extraction_counts_per_posting_not_mentions():
    text = "Python Python Python, SQL, AWS and communication."
    found = extract_skills_deterministic(text)
    assert {"Python", "SQL", "AWS", "Communication"} <= found
    evidence = merge_skill_evidence({"p1": found})
    assert {item.skill: item.posting_count for item in evidence}["Python"] == 1


def test_relevance_filters_work_mode_and_seniority():
    postings = [
        make_posting(1, title="Data Analyst"),
        make_posting(2, title="Data Analyst", remote=True),
        make_posting(3, title="Junior Data Analyst"),
    ]
    relevant, _, notes = filter_relevant_postings(
        postings, role="Data Analyst", work_mode="remote"
    )
    assert [item["id"] for item in relevant] == ["posting-2"]
    assert notes

    relevant, _, _ = filter_relevant_postings(
        postings, role="Data Analyst", seniority="Senior"
    )
    assert "posting-3" not in {item["id"] for item in relevant}


def test_confidence_thresholds_are_documented_and_enforced():
    assert "High" in CONFIDENCE_THRESHOLDS
    assert assign_confidence(10, 20, 0.5) == "High"
    assert assign_confidence(5, 10, 0.5) == "Medium"
    assert assign_confidence(4, 4, 1.0) == "Low"
    assert assign_confidence(9, 20, 0.45) == "Medium"
    assert assign_confidence(0, 0, 0.0) == "Low"


def test_analysis_calculates_salary_and_skill_metrics(data_postings):
    analysis = analyze_market(
        data_postings,
        role="Data Analyst",
        location="Bangalore, India",
        target_currency="INR",
        total_fetched=8,
        duplicates_removed=2,
        llm=None,
    )
    assert analysis.analyzed_postings == 6
    assert analysis.demand.unique_employers == 6
    assert analysis.compensation.sample_size == 5
    assert analysis.compensation.disclosure_rate == 0.8333
    assert analysis.compensation.median == 1_500_000
    assert analysis.compensation.p25 == 1_300_000
    assert analysis.compensation.p75 == 1_700_000
    skills = {item.skill: item for item in analysis.skills}
    assert skills["Python"].posting_count == 6
    assert skills["SQL"].posting_count == 6
    assert skills["Python"].posting_ids
    assert analysis.notes


def test_outlook_uses_sample_and_employer_breadth():
    def postings(count: int, employers: int) -> list[dict]:
        return [
            make_posting(
                index,
                company=f"Company {index % employers}",
                salary_min=1_000_000,
                salary_max=1_200_000,
            )
            for index in range(count)
        ]

    small = analyze_market(
        postings(4, 4),
        role="Data Analyst",
        location="Bangalore, India",
        target_currency="INR",
        total_fetched=4,
        duplicates_removed=0,
    )
    assert derive_outlook(small)[0] == "Hard to fill"

    favourable = analyze_market(
        postings(12, 6),
        role="Data Analyst",
        location="Bangalore, India",
        target_currency="INR",
        total_fetched=12,
        duplicates_removed=0,
    )
    assert derive_outlook(favourable)[0] == "Favourable"

    competitive = analyze_market(
        postings(30, 15),
        role="Data Analyst",
        location="Bangalore, India",
        target_currency="INR",
        total_fetched=30,
        duplicates_removed=0,
    )
    assert derive_outlook(competitive)[0] == "Competitive"


class _FakeStructured:
    def __init__(self, calls: list[int]) -> None:
        self.calls = calls

    def invoke(self, prompt: str) -> SkillBatchResult:
        ids = re.findall(r"- id: (posting-\d+)", prompt)
        self.calls.append(len(ids))
        return SkillBatchResult(
            postings=[
                PostingSkills(posting_id=posting_id, skills=["Python", "Kubernetes"])
                for posting_id in ids
            ]
        )


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def with_structured_output(self, schema):
        assert schema is SkillBatchResult
        return _FakeStructured(self.calls)


def test_more_than_200_postings_are_batched_for_llm_skills():
    postings = [
        make_posting(
            index,
            title="Data Analyst",
            company=f"Company {index}",
            description="Python SQL dashboards.",
            salary_min=1_000_000,
            salary_max=1_200_000,
        )
        for index in range(201)
    ]
    llm = _FakeLLM()
    notes: list[str] = []
    evidence = _llm_skill_evidence(postings, llm, notes)
    assert len(llm.calls) == 11
    assert len(evidence) == 201
    assert all("Kubernetes" in skills for skills in evidence.values())
    assert any("11 batch" in note for note in notes)
