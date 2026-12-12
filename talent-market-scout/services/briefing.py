"""Build the validated MarketBrief and render JSON/Markdown downloads."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from agent.prompts import BRIEF_HUMAN, BRIEF_SYSTEM
from agent.schemas import (
    CompensationSummary,
    DemandSummary,
    Insight,
    LLMInterpretation,
    MarketAnalysis,
    MarketBrief,
    PostingReference,
    Recommendation,
)
from services.analysis import (
    CONFIDENCE_THRESHOLDS,
    assign_confidence,
    derive_outlook,
)
from services.salary import format_money


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def salary_band_text(analysis: MarketAnalysis) -> str:
    compensation = analysis.compensation
    if compensation.median is None:
        return "Not available — insufficient disclosed salary data"
    return (
        f"{format_money(compensation.p25, compensation.target_currency)} – "
        f"{format_money(compensation.p75, compensation.target_currency)} "
        f"per year (median {format_money(compensation.median, compensation.target_currency)})"
    )


def data_limitations(
    analysis: MarketAnalysis,
    *,
    target_postings: int,
    retry_count: int,
    api_unavailable: bool,
    errors: list[str],
    llm_available: bool,
    llm_skills_used: bool,
) -> list[str]:
    """Build transparent limitations from the actual run."""
    limitations: list[str] = []
    total = analysis.demand.total_postings
    compensation = analysis.compensation

    if total == 0:
        limitations.append(
            "No relevant live postings were available, so no demand, salary or "
            "skill statistics are reported."
        )
    elif total < target_postings:
        limitations.append(
            f"Sample size is below target: {total} unique relevant posting(s) "
            f"against a target of {target_postings}. Results are indicative, not a "
            "complete picture of the market."
        )
    if 0 < total < 10:
        limitations.append(
            f"Very small sample ({total} postings); treat every metric as low "
            "confidence."
        )
    if retry_count >= 2 and total < target_postings:
        limitations.append(
            "Search broadening stopped after the maximum of two retries, so some "
            "relevant postings may still be missing."
        )
    if compensation.sample_size == 0 and total > 0:
        limitations.append(
            "No usable disclosed salary data was found; median and percentile "
            "salaries are not available."
        )
    elif compensation.sample_size < 5 and total > 0:
        limitations.append(
            f"Only {compensation.sample_size} usable salary observation(s) were "
            "available; salary figures are not statistically robust."
        )
    if total > 0 and compensation.disclosure_rate < 0.5:
        limitations.append(
            f"Only {compensation.disclosure_rate:.0%} of relevant postings "
            "disclosed usable salary, so compensation may not represent the market."
        )
    if compensation.excluded_predicted:
        limitations.append(
            f"{compensation.excluded_predicted} predicted Adzuna salary value(s) "
            "were excluded because they were not disclosed by employers."
        )
    if compensation.excluded_currency:
        limitations.append(
            f"{compensation.excluded_currency} salary observation(s) used a "
            "currency outside the static FX table and were excluded."
        )
    if compensation.sample_size and any(
        word in note.lower() for note in compensation.notes for word in ["converted", "fx"]
    ):
        limitations.append(
            "Currency conversion uses approximate static FX rates, not live "
            "exchange rates; converted salaries are estimates."
        )
    if compensation.sample_size:
        limitations.append(
            "Adzuna salary fields are treated as annual amounts; salaries parsed "
            "from descriptions are annualized with standard full-time assumptions."
        )

    limitations.append(
        "Data source is a single jobs API (Adzuna); it may not cover every live "
        "vacancy, and duplicate or reposted adverts can affect counts."
    )
    if api_unavailable:
        limitations.append(
            "The live jobs API could not be reached during this run. No market "
            "evidence is presented beyond the available postings."
        )
    for error in errors:
        limitations.append(f"API/runtime issue: {error}")
    if not llm_available:
        limitations.append(
            "No LLM was configured, so narrative text and recommendations were "
            "generated deterministically from calculated metrics."
        )
    elif not llm_skills_used and total:
        limitations.append(
            "LLM-assisted skill discovery did not add usable skills; the "
            "deterministic taxonomy was used."
        )
    if total > 200:
        limitations.append(
            "Large sample: skill extraction was batched to keep prompts "
            "manageable; batch failures would fall back to deterministic skills."
        )
    return _dedupe(limitations)


def _fallback_interpretation(analysis: MarketAnalysis) -> LLMInterpretation:
    """Create a useful brief when no LLM is configured or the LLM fails."""
    total = analysis.demand.total_postings
    compensation = analysis.compensation
    top_skills = analysis.skills[:3]

    if total == 0:
        summary = (
            f"No relevant live postings were retrieved for {analysis.role} in "
            f"{analysis.location}. No market statistics are reported. Check the "
            "location, API credentials or search terms and try again."
        )
    else:
        skill_part = (
            f"The most requested skill is {top_skills[0].skill} "
            f"({top_skills[0].posting_count} of {total} postings)."
            if top_skills
            else "No skills were identified from the posting text."
        )
        salary_part = (
            f"The median disclosed annual salary is "
            f"{format_money(compensation.median, compensation.target_currency)} "
            f"({compensation.disclosure_rate:.0%} of postings disclosed usable salary)."
            if compensation.median is not None
            else "Salary data was insufficient to calculate a median."
        )
        summary = (
            f"{total} unique relevant postings from {analysis.demand.unique_employers} "
            f"employers were found for {analysis.role} in {analysis.location}. "
            f"{skill_part} {salary_part}"
        )

    insights: list[Insight] = []
    if total == 0:
        insights.append(
            Insight(
                finding="No live postings were available for analysis.",
                confidence="Low",
                supporting_posting_count=0,
                explanation="No demand or compensation conclusion can be drawn.",
            )
        )
    else:
        for skill in top_skills:
            insights.append(
                Insight(
                    finding=f"{skill.skill} is requested in {skill.posting_count} postings.",
                    confidence=assign_confidence(
                        skill.posting_count, total, skill.share
                    ),
                    supporting_posting_count=skill.posting_count,
                    explanation=(
                        f"{skill.share:.0%} of the analysed postings mention "
                        f"{skill.skill}; supporting posting ids are included in the report."
                    ),
                )
            )
        if compensation.median is not None:
            insights.append(
                Insight(
                    finding=(
                        f"Median disclosed annual salary is "
                        f"{format_money(compensation.median, compensation.target_currency)}."
                    ),
                    confidence=assign_confidence(
                        compensation.sample_size, total, compensation.disclosure_rate
                    ),
                    supporting_posting_count=compensation.sample_size,
                    explanation=(
                        f"Calculated from {compensation.sample_size} usable salary "
                        f"observation(s), {compensation.disclosure_rate:.0%} of postings."
                    ),
                )
            )
        else:
            insights.append(
                Insight(
                    finding="Disclosed salary data was insufficient for a median.",
                    confidence="Low",
                    supporting_posting_count=0,
                    explanation=(
                        f"{compensation.excluded_missing} postings had no usable "
                        "salary; missing values were not imputed."
                    ),
                )
            )
        insights.append(
            Insight(
                finding=(
                    f"{analysis.demand.unique_employers} unique employers posted "
                    f"{total} relevant roles."
                ),
                confidence=assign_confidence(total, total, 1.0),
                supporting_posting_count=total,
                explanation=(
                    "Employer breadth is based on normalized employer names in the "
                    "analysed postings."
                ),
            )
        )

    skills = [skill.skill for skill in analysis.skills[:5]]
    salary_band = salary_band_text(analysis)
    recommendations = [
        Recommendation(
            action="Publish a transparent salary band and prioritise the most requested skills.",
            suggested_job_title=analysis.role,
            suggested_salary_band=salary_band,
            skills_to_prioritize=skills,
            rationale=(
                "Salary transparency and the skills most frequently requested by "
                "employers improve relevance and response quality."
            ),
        )
    ]
    if skills:
        recommendations.append(
            Recommendation(
                action="Screen and interview for the highest-signal skills first.",
                suggested_job_title=analysis.role,
                suggested_salary_band=salary_band,
                skills_to_prioritize=skills[:3],
                rationale=(
                    f"These skills appear most often in the {total} analysed "
                    "postings and are the clearest market signal."
                ),
            )
        )

    return LLMInterpretation(
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        data_limitations=[],
    )


def _format_demand(analysis: MarketAnalysis) -> str:
    demand = analysis.demand
    employers = ", ".join(
        f"{item.employer} ({item.posting_count})" for item in demand.top_employers
    )
    return (
        f"- Total relevant postings: {demand.total_postings}\n"
        f"- Unique employers: {demand.unique_employers}\n"
        f"- Posted in last 14 days: {demand.postings_last_14_days}\n"
        f"- Posted in last 30 days: {demand.postings_last_30_days}\n"
        f"- Median posting age (days): {demand.median_posting_age_days}\n"
        f"- Top employers: {employers or 'none'}"
    )


def _format_compensation(analysis: MarketAnalysis) -> str:
    comp = analysis.compensation
    return (
        f"- Currency/period: {comp.target_currency} annual\n"
        f"- Median: {comp.median}\n"
        f"- P25: {comp.p25}\n"
        f"- P75: {comp.p75}\n"
        f"- Salary sample: {comp.sample_size} of {comp.total_postings} postings "
        f"({comp.disclosure_rate:.0%} disclosure)\n"
        f"- Excluded: {comp.excluded_missing} missing, "
        f"{comp.excluded_predicted} predicted, {comp.excluded_currency} currency, "
        f"{comp.excluded_unparseable} unparseable"
    )


def _format_skills(analysis: MarketAnalysis) -> str:
    if not analysis.skills:
        return "- No skills identified"
    return "\n".join(
        f"- {skill.skill}: {skill.posting_count} postings ({skill.share:.0%})"
        for skill in analysis.skills[:10]
    )


def _try_llm_interpretation(
    analysis: MarketAnalysis,
    *,
    llm: Any,
    target_postings: int,
    limitations: list[str],
) -> tuple[LLMInterpretation | None, str | None]:
    """Call the LLM with structured output, retrying once on invalid output."""
    prompt = BRIEF_HUMAN.format(
        role=analysis.role,
        location=analysis.location,
        analysed=analysis.analyzed_postings,
        target=target_postings,
        fetched=analysis.total_fetched,
        duplicates=analysis.duplicates_removed,
        demand=_format_demand(analysis),
        compensation=_format_compensation(analysis),
        skills=_format_skills(analysis),
        employers=", ".join(
            f"{item.employer} ({item.posting_count})"
            for item in analysis.demand.top_employers
        )
        or "none",
        notes="\n".join(f"- {note}" for note in analysis.notes) or "- none",
        limitations="\n".join(f"- {item}" for item in limitations) or "- none",
    )
    try:
        structured = llm.with_structured_output(LLMInterpretation)
    except Exception as exc:
        return None, f"LLM structured output setup failed: {type(exc).__name__}"

    last_error: str | None = None
    for _attempt in range(2):
        try:
            result = structured.invoke(
                [("system", BRIEF_SYSTEM), ("human", prompt)]
            )
            if isinstance(result, LLMInterpretation):
                return result, None
            # Some providers return a dict; validate it explicitly.
            return LLMInterpretation.model_validate(result), None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return None, last_error


def _sanitize_insights(
    interpretation: LLMInterpretation,
    analysis: MarketAnalysis,
    notes: list[str],
) -> list[Insight]:
    """Clamp LLM counts/confidence to the evidence actually analysed."""
    sanitized: list[Insight] = []
    total = analysis.analyzed_postings
    clamped = 0
    for item in interpretation.insights[:6]:
        support = max(0, item.supporting_posting_count)
        if support > total:
            support = total
            clamped += 1
        share = support / total if total else 0.0
        sanitized.append(
            Insight(
                finding=item.finding.strip(),
                confidence=assign_confidence(support, total, share),
                supporting_posting_count=support,
                explanation=item.explanation.strip(),
            )
        )
    if clamped:
        notes.append(
            f"Clamped {clamped} LLM insight support count(s) to the analysed sample "
            f"of {total} postings."
        )
    return sanitized


def _sanitize_recommendations(
    interpretation: LLMInterpretation,
    analysis: MarketAnalysis,
) -> list[Recommendation]:
    fallback_band = salary_band_text(analysis)
    top_skills = [skill.skill for skill in analysis.skills[:5]]
    recommendations: list[Recommendation] = []
    for item in interpretation.recommendations[:3]:
        band = item.suggested_salary_band.strip()
        if not band or "not available" in band.lower():
            band = fallback_band
        skills = [skill for skill in item.skills_to_prioritize if skill.strip()]
        recommendations.append(
            Recommendation(
                action=item.action.strip() or "Review the hiring plan against this report.",
                suggested_job_title=item.suggested_job_title.strip() or analysis.role,
                suggested_salary_band=band,
                skills_to_prioritize=skills[:8] or top_skills,
                rationale=item.rationale.strip(),
            )
        )
    return recommendations


def _evidence(postings: list[dict], analysis: MarketAnalysis) -> list[PostingReference]:
    analyzed_ids = set(analysis.analyzed_posting_ids)
    references: list[PostingReference] = []
    for posting in postings:
        posting_id = str(posting.get("id") or "")
        if analyzed_ids and posting_id not in analyzed_ids:
            continue
        references.append(
            PostingReference(
                id=posting_id,
                title=str(posting.get("title") or ""),
                company=str(posting.get("company") or ""),
                location=str(posting.get("location") or ""),
                url=str(posting.get("url") or ""),
                posted_date=posting.get("created"),
            )
        )
    return references


def generate_market_brief(
    analysis: MarketAnalysis,
    *,
    postings: list[dict],
    target_postings: int,
    retry_count: int,
    api_unavailable: bool,
    errors: list[str],
    run_notes: list[str],
    llm: Any | None = None,
) -> MarketBrief:
    """Build the final Pydantic-validated brief."""
    limitations = data_limitations(
        analysis,
        target_postings=target_postings,
        retry_count=retry_count,
        api_unavailable=api_unavailable,
        errors=errors,
        llm_available=llm is not None,
        llm_skills_used=any("LLM-assisted skill extraction ran" in n for n in analysis.notes),
    )

    interpretation: LLMInterpretation | None = None
    generation_method = "deterministic_fallback"
    generation_notes: list[str] = []
    if llm is not None:
        interpretation, error = _try_llm_interpretation(
            analysis, llm=llm, target_postings=target_postings, limitations=limitations
        )
        if interpretation is not None:
            generation_method = "llm"
        elif error:
            generation_notes.append(
                f"LLM brief generation failed after two attempts; deterministic "
                f"fallback used ({error.split(':')[0]})."
            )

    if interpretation is None:
        interpretation = _fallback_interpretation(analysis)
        if llm is None:
            generation_notes.append(
                "Brief generated deterministically because no LLM is configured."
            )

    insights = _sanitize_insights(interpretation, analysis, generation_notes)
    if not insights:
        insights = _fallback_interpretation(analysis).insights

    recommendations = _sanitize_recommendations(interpretation, analysis)
    if not recommendations:
        recommendations = _fallback_interpretation(analysis).recommendations

    if generation_method == "llm":
        generation_notes.append(
            "Narrative, insights and recommendations were generated by the LLM from "
            "the deterministic statistics in this report."
        )
    generation_notes.append(
        "All demand, compensation and skill counts are calculated in Python; "
        "LLM insights are interpretations of those numbers."
    )
    generation_notes.append(
        f"Confidence thresholds — {CONFIDENCE_THRESHOLDS.replace(chr(10), ' ')}"
    )

    outlook, outlook_explanation = derive_outlook(analysis)
    all_limitations = _dedupe(limitations + interpretation.data_limitations)

    return MarketBrief(
        role=analysis.role,
        location=analysis.location,
        summary=interpretation.summary.strip(),
        demand=DemandSummary(
            total_postings=analysis.demand.total_postings,
            unique_employers=analysis.demand.unique_employers,
            postings_last_14_days=analysis.demand.postings_last_14_days,
            postings_last_30_days=analysis.demand.postings_last_30_days,
            median_posting_age_days=analysis.demand.median_posting_age_days,
            top_employers=analysis.demand.top_employers,
        ),
        compensation=CompensationSummary(
            target_currency=analysis.compensation.target_currency,
            sample_size=analysis.compensation.sample_size,
            total_postings=analysis.compensation.total_postings,
            disclosure_rate=analysis.compensation.disclosure_rate,
            median=analysis.compensation.median,
            p25=analysis.compensation.p25,
            p75=analysis.compensation.p75,
            excluded_missing=analysis.compensation.excluded_missing,
            excluded_predicted=analysis.compensation.excluded_predicted,
            excluded_currency=analysis.compensation.excluded_currency,
            excluded_unparseable=analysis.compensation.excluded_unparseable,
            limitations=analysis.compensation.notes,
        ),
        top_skills=analysis.skills[:10],
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        hiring_outlook_explanation=outlook_explanation,
        run_notes=_dedupe(list(run_notes) + analysis.notes + generation_notes),
        data_limitations=all_limitations,
        evidence=_evidence(postings, analysis),
        analyzed_posting_count=analysis.analyzed_postings,
        generated_at=datetime.now(timezone.utc).isoformat(),
        generation_method=generation_method,
    )


def brief_to_json(brief: MarketBrief) -> str:
    """Pretty JSON download."""
    return brief.model_dump_json(indent=2)


def brief_to_markdown(brief: MarketBrief) -> str:
    """Readable Markdown download with all calculated metrics and evidence."""
    comp = brief.compensation
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} in {brief.location}",
        "",
        f"*Generated {brief.generated_at} · "
        f"{brief.generation_method.replace('_', ' ')}*",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Key metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Relevant unique postings | {brief.demand.total_postings} |",
        f"| Unique employers | {brief.demand.unique_employers} |",
        f"| Salary median (annual) | {format_money(comp.median, comp.target_currency)} |",
        (
            "| Middle 50% salary range | "
            f"{format_money(comp.p25, comp.target_currency)} – "
            f"{format_money(comp.p75, comp.target_currency)} |"
        ),
        f"| Salary disclosure | {comp.disclosure_rate:.0%} ({comp.sample_size}/{comp.total_postings}) |",
        f"| Postings in last 14 days | {brief.demand.postings_last_14_days} |",
        f"| Postings in last 30 days | {brief.demand.postings_last_30_days} |",
        f"| Median posting age | {brief.demand.median_posting_age_days if brief.demand.median_posting_age_days is not None else 'Not available'} days |",
        f"| Hiring outlook | {brief.hiring_outlook} |",
        "",
        f"**Outlook:** {brief.hiring_outlook_explanation}",
        "",
        "### Salary exclusions",
        "",
        f"{comp.excluded_missing} missing, {comp.excluded_predicted} predicted, "
        f"{comp.excluded_currency} unsupported currency, "
        f"{comp.excluded_unparseable} unparseable.",
        "",
        "## Most requested skills",
        "",
    ]

    if brief.top_skills:
        lines.extend(["| Skill | Postings | Share |", "|---|---:|---:|"])
        for skill in brief.top_skills:
            lines.append(
                f"| {skill.skill} | {skill.posting_count} | {skill.share:.0%} |"
            )
    else:
        lines.append("No skills were identified from the analysed postings.")

    lines.extend(["", "## Evidence-backed insights", ""])
    for insight in brief.insights:
        lines.extend(
            [
                f"### {insight.finding}",
                "",
                f"- **Confidence:** {insight.confidence}",
                f"- **Supporting postings:** {insight.supporting_posting_count}",
                f"- {insight.explanation}",
                "",
            ]
        )

    lines.extend(["## Recommendations", ""])
    for rec in brief.recommendations:
        lines.extend(
            [
                f"### {rec.action}",
                "",
                f"- **Suggested job title:** {rec.suggested_job_title}",
                f"- **Suggested salary band:** {rec.suggested_salary_band}",
                f"- **Skills to prioritise:** {', '.join(rec.skills_to_prioritize) or 'None identified'}",
                f"- **Why:** {rec.rationale}",
                "",
            ]
        )

    lines.extend(
        [
            "## Data limitations",
            "",
            *[f"- {item}" for item in brief.data_limitations],
            "",
            "## Methodology notes",
            "",
            *[f"- {item}" for item in brief.run_notes],
            "",
            "## Source postings",
            "",
        ]
    )
    for ref in brief.evidence[:20]:
        label = f"{ref.title} — {ref.company} ({ref.location})"
        lines.append(f"- [{label}]({ref.url})" if ref.url else f"- {label} (id: {ref.id})")
    if len(brief.evidence) > 20:
        lines.append(
            f"- *{len(brief.evidence) - 20} more source postings are listed in the JSON download.*"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "*Salary figures are annualized. Missing salaries are not imputed. "
            "Confidence tags: High = ≥20 analysed postings, ≥10 supporting, ≥30% share; "
            "Medium = ≥10 analysed and ≥5 supporting; Low = smaller/incomplete sample. "
            "See the JSON report for full posting ids and traceability.*",
            "",
        ]
    )
    return "\n".join(lines)


def brief_as_dict(brief: MarketBrief) -> dict:
    """JSON-safe dictionary for Streamlit display/tests."""
    return json.loads(brief.model_dump_json())
