"""Deterministic market analysis with optional LLM-assisted skill discovery.

Calculated metrics always come from Python. The LLM contributes only extra
skill labels from descriptions; those labels are normalized and merged with the
deterministic taxonomy, and every count remains traceable to posting ids.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from agent.schemas import (
    CompensationAnalysis,
    DemandAnalysis,
    EmployerDemand,
    MarketAnalysis,
    SkillBatchResult,
    SkillEvidence,
)
from services.deduplication import normalize_employer
from services.salary import build_salary_entries, summarize_salaries
from services.skill_normalizer import (
    chunked,
    extract_skills_deterministic,
    merge_skill_evidence,
    normalize_skill,
)

ROLE_STOPWORDS = {
    "and",
    "the",
    "for",
    "with",
    "job",
    "jobs",
    "role",
    "position",
    "remote",
    "hybrid",
    "onsite",
    "on-site",
    "senior",
    "junior",
    "mid",
    "lead",
    "principal",
    "staff",
    "entry",
    "level",
}

WORK_MODE_PATTERNS = {
    "remote": re.compile(r"\b(remote|work from home|wfh|fully distributed)\b", re.IGNORECASE),
    "hybrid": re.compile(r"\bhybrid\b", re.IGNORECASE),
    "on-site": re.compile(r"\b(on[- ]?site|in[- ]office|in person)\b", re.IGNORECASE),
}

CONFIDENCE_THRESHOLDS = """
High   = at least 20 analysed postings, at least 10 supporting postings, and
         evidence in at least 30% of the sample.
Medium = at least 10 analysed postings and at least 5 supporting postings.
Low    = anything smaller or incomplete.
""".strip()


def _role_tokens(role: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9+#.]+", role.lower())
        if len(token) >= 3 and token not in ROLE_STOPWORDS
    ]


def _work_mode_of(text: str) -> str | None:
    for mode, pattern in WORK_MODE_PATTERNS.items():
        if pattern.search(text):
            return mode
    return None


def filter_relevant_postings(
    postings: list[dict],
    *,
    role: str,
    seniority: str | None = None,
    work_mode: str | None = None,
) -> tuple[list[dict], int, list[str]]:
    """Apply transparent relevance filters beyond the API query.

    Returns ``(relevant, excluded_count, notes)``. The filters are intentionally
    conservative and every exclusion reason is reported.
    """
    tokens = _role_tokens(role)
    generic_role = len(tokens) <= 1
    wanted_mode = (work_mode or "").strip().lower() or None
    if wanted_mode == "onsite":
        wanted_mode = "on-site"

    relevant: list[dict] = []
    excluded_role = 0
    excluded_seniority = 0
    excluded_mode = 0
    excluded_empty = 0

    for posting in postings:
        title = str(posting.get("title") or "")
        description = str(posting.get("description") or "")
        combined = f"{title}\n{description}"
        title_lower = title.lower()

        if not title.strip():
            excluded_empty += 1
            continue

        if tokens:
            title_match = any(token in title_lower for token in tokens)
            description_match = any(token in description.lower() for token in tokens)
            if not title_match and not (generic_role and description_match):
                excluded_role += 1
                continue

        if seniority:
            level = seniority.lower()
            if level in {"senior", "lead", "principal"}:
                if re.search(r"\b(intern|graduate|entry[- ]level|junior)\b", title_lower) and not re.search(
                    r"\b(senior|lead|principal|staff)\b", title_lower
                ):
                    excluded_seniority += 1
                    continue
            elif level in {"junior", "entry", "graduate"}:
                if re.search(r"\b(senior|lead|principal|staff|head)\b", title_lower):
                    excluded_seniority += 1
                    continue

        if wanted_mode:
            detected = _work_mode_of(combined)
            if detected != wanted_mode:
                excluded_mode += 1
                continue

        relevant.append(posting)

    notes: list[str] = []
    total_excluded = excluded_role + excluded_seniority + excluded_mode + excluded_empty
    if total_excluded:
        parts = []
        if excluded_role:
            parts.append(f"{excluded_role} did not match the role")
        if excluded_seniority:
            parts.append(f"{excluded_seniority} did not match the seniority")
        if excluded_mode:
            parts.append(f"{excluded_mode} did not state the requested work mode")
        if excluded_empty:
            parts.append(f"{excluded_empty} had no title")
        notes.append("Relevance filter excluded " + ", ".join(parts) + ".")
    if wanted_mode:
        notes.append(
            "Work mode was filtered from posting text because Adzuna does not "
            "provide a structured work-arrangement field."
        )
    return relevant, total_excluded, notes


def _parse_created(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _demand_analysis(postings: list[dict], now: datetime) -> DemandAnalysis:
    employer_counts: Counter[str] = Counter()
    employer_display: dict[str, str] = {}
    ages: list[float] = []
    last_14 = 0
    last_30 = 0

    for posting in postings:
        company = str(posting.get("company") or "Unknown employer").strip()
        key = normalize_employer(company)
        employer_counts[key] += 1
        employer_display.setdefault(key, company)

        created = _parse_created(posting.get("created"))
        if created:
            age_days = max((now - created).total_seconds() / 86400, 0)
            ages.append(age_days)
            if age_days <= 14:
                last_14 += 1
            if age_days <= 30:
                last_30 += 1

    top_employers = [
        EmployerDemand(employer=employer_display[key], posting_count=count)
        for key, count in employer_counts.most_common(5)
    ]
    return DemandAnalysis(
        total_postings=len(postings),
        unique_employers=len(employer_counts),
        postings_last_14_days=last_14,
        postings_last_30_days=last_30,
        median_posting_age_days=round(sum(ages) / len(ages), 1) if ages else None,
        top_employers=top_employers,
    )


def _llm_skill_evidence(
    postings: list[dict],
    llm: Any,
    notes: list[str],
    batch_size: int = 20,
) -> dict[str, set[str]]:
    """Ask the LLM for extra skills, in small batches.

    A batch of 20 keeps prompts manageable. With 201+ postings this means 11+
    calls rather than one enormous prompt. Failures fall back to deterministic
    extraction for that batch and are disclosed in the report.
    """
    per_posting: dict[str, set[str]] = {}
    batches = list(chunked(postings, batch_size))
    failures = 0
    try:
        structured = llm.with_structured_output(SkillBatchResult)
    except Exception as exc:  # provider may not support structured output
        notes.append(f"LLM skill extraction was unavailable: {type(exc).__name__}.")
        return per_posting

    for batch_number, batch in enumerate(batches, start=1):
        posting_lines = []
        for posting in batch:
            posting_lines.append(
                f"- id: {posting.get('id')}\n"
                f"  title: {posting.get('title', '')}\n"
                f"  description: {str(posting.get('description', ''))[:1500]}"
            )
        prompt = (
            "Extract only technical and professional skills that are explicitly "
            "mentioned in each job posting. Do not infer unstated skills. Return "
            "the exact posting_id from the input. Use short canonical labels "
            "(for example Python, SQL, AWS, Communication).\n\n"
            + "\n\n".join(posting_lines)
        )

        result: SkillBatchResult | None = None
        for _attempt in range(2):
            try:
                result = structured.invoke(prompt)
                if isinstance(result, SkillBatchResult):
                    break
            except Exception:
                result = None
        if result is None:
            failures += 1
            continue

        valid_ids = {str(posting.get("id")) for posting in batch}
        for posting_skills in result.postings:
            posting_id = str(posting_skills.posting_id)
            if posting_id not in valid_ids:
                continue
            normalized = {
                skill
                for skill in (normalize_skill(raw) for raw in posting_skills.skills)
                if skill
            }
            per_posting.setdefault(posting_id, set()).update(normalized)

    notes.append(
        f"LLM-assisted skill extraction ran on {len(postings)} postings in "
        f"{len(batches)} batch(es) of up to {batch_size}."
    )
    if failures:
        notes.append(
            f"LLM skill extraction failed for {failures} batch(es); deterministic "
            "taxonomy results were retained for those postings."
        )
    return per_posting


def assign_confidence(
    support_count: int,
    sample_size: int,
    share: float | None = None,
) -> str:
    """Deterministic confidence tag.

    Thresholds are documented in ``CONFIDENCE_THRESHOLDS`` and in the README.
    """
    if sample_size <= 0 or support_count <= 0:
        return "Low"
    observed_share = share if share is not None else support_count / sample_size
    if sample_size >= 20 and support_count >= 10 and observed_share >= 0.30:
        return "High"
    if sample_size >= 10 and support_count >= 5:
        return "Medium"
    return "Low"


def derive_outlook(analysis: MarketAnalysis) -> tuple[str, str]:
    """Map observed posting volume/employer breadth to the required enum.

    This is an indicator of market activity, not a forecast. With too little
    data the value defaults to "Hard to fill" but the explanation states that
    the outlook is not assessable.
    """
    total = analysis.demand.total_postings
    employers = analysis.demand.unique_employers
    if total < 5:
        return (
            "Hard to fill",
            "Not assessable: fewer than five relevant live postings were found, "
            "so there is not enough evidence for a market outlook.",
        )
    if total >= 30 and employers >= 15:
        return (
            "Competitive",
            "Many employers are advertising similar roles, indicating a "
            "competitive market for this talent.",
        )
    if total >= 10 and employers >= 5:
        return (
            "Favourable",
            "A healthy volume of postings from multiple employers suggests a "
            "workable hiring market.",
        )
    return (
        "Hard to fill",
        "Few employers are advertising this role, suggesting a thin or "
        "specialised talent market.",
    )


def analyze_market(
    postings: list[dict],
    *,
    role: str,
    location: str,
    target_currency: str,
    total_fetched: int,
    duplicates_removed: int,
    seniority: str | None = None,
    work_mode: str | None = None,
    llm: Any | None = None,
    extra_notes: list[str] | None = None,
) -> MarketAnalysis:
    """Run the full deterministic analysis pipeline."""
    now = datetime.now(timezone.utc)
    notes = list(extra_notes or [])

    relevant, excluded_irrelevant, relevance_notes = filter_relevant_postings(
        postings,
        role=role,
        seniority=seniority,
        work_mode=work_mode,
    )
    notes.extend(relevance_notes)

    demand = _demand_analysis(relevant, now)

    entries, exclusions, salary_notes = build_salary_entries(relevant, target_currency)
    compensation: CompensationAnalysis = summarize_salaries(
        entries,
        target_currency=target_currency,
        total_postings=len(relevant),
        exclusions=exclusions,
        notes=salary_notes,
    )

    # Deterministic extraction for every posting.
    per_posting: dict[str, set[str]] = {}
    for posting in relevant:
        posting_id = str(posting.get("id") or "")
        if not posting_id:
            continue
        per_posting[posting_id] = extract_skills_deterministic(
            f"{posting.get('title', '')}\n{posting.get('description', '')}"
        )

    llm_used = False
    if llm is not None and relevant:
        llm_skills = _llm_skill_evidence(relevant, llm, notes)
        for posting_id, skills in llm_skills.items():
            per_posting.setdefault(posting_id, set()).update(skills)
        llm_used = bool(llm_skills)

    skills: list[SkillEvidence] = merge_skill_evidence(per_posting)
    notes.append(
        f"Skills were counted once per posting using {len(skills)} canonical "
        "labels; posting ids are retained as evidence."
    )

    if len(relevant) > 200:
        notes.append(
            f"Large sample: {len(relevant)} postings were analysed in batches of "
            "20 for LLM skill extraction."
        )
    if len(relevant) < 10:
        notes.append(
            f"Small sample: only {len(relevant)} relevant posting(s) were available."
        )

    if not relevant:
        notes.append("No relevant postings were available, so no market statistics are reported.")
    if not llm_used:
        notes.append(
            "LLM skill discovery was not used; skills come from the deterministic "
            "taxonomy."
        )

    return MarketAnalysis(
        role=role,
        location=location,
        analyzed_postings=len(relevant),
        analyzed_posting_ids=[
            str(posting.get("id")) for posting in relevant if posting.get("id")
        ],
        total_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        excluded_irrelevant=excluded_irrelevant,
        demand=demand,
        compensation=compensation,
        skills=skills,
        notes=notes,
        analyzed_at=now.isoformat(),
    )
