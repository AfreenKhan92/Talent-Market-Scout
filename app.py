"""Talent Market Scout — Streamlit interface.

The UI is deliberately thin: it starts the graph, shows progress, collects
clarification answers, and renders the validated MarketBrief. All agent logic
lives in agent/, services/ and tools/.
"""

from __future__ import annotations

import re
import traceback
from typing import Any

import streamlit as st
from langgraph.types import Command

from agent.graph import NODE_PROGRESS, build_graph
from agent.schemas import MarketBrief
from agent.state import create_initial_state, graph_config, make_thread_id
from services.briefing import brief_to_json, brief_to_markdown
from services.salary import format_money
from utils.config import get_settings

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PURPLE = "#5b2c8d"

st.markdown(
    """
    <style>
    .stApp { background: #faf9fc; color: #211a2e; }
    h1, h2, h3 { color: #2f1b4d; letter-spacing: -0.01em; }
    a { color: #5b2c8d; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e9e1f4;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] { color: #6b5d7c; }
    .scout-header {
        border-left: 5px solid #5b2c8d;
        padding: 4px 0 4px 16px;
        margin-bottom: 6px;
    }
    .scout-subtitle { color: #6b5d7c; margin-top: -8px; }
    .confidence-high { color: #1f7a4d; font-weight: 600; }
    .confidence-medium { color: #a66a00; font-weight: 600; }
    .confidence-low { color: #a13c3c; font-weight: 600; }
    .outlook {
        background: #f3edfb;
        border: 1px solid #e0d2f3;
        border-radius: 10px;
        padding: 14px 16px;
        margin: 8px 0 16px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    """One graph + MemorySaver for the app session."""
    return build_graph()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned or "report"


def _confidence_markdown(confidence: str) -> str:
    css = {
        "High": "confidence-high",
        "Medium": "confidence-medium",
        "Low": "confidence-low",
    }.get(confidence, "confidence-low")
    return f'<span class="{css}">{confidence}</span>'


def _as_questions(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    questions = payload.get("questions") or []
    normalized: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        if hasattr(question, "model_dump"):
            normalized.append(question.model_dump())
        elif isinstance(question, dict):
            normalized.append(question)
        else:
            normalized.append(
                {
                    "id": f"q-{index}",
                    "field": "other",
                    "question": str(question),
                }
            )
    return normalized


def run_graph(graph, payload: Any, *, resume: bool = False) -> None:
    """Stream the graph and persist progress/result in session state."""
    thread_id = st.session_state.thread_id
    config = graph_config(thread_id)
    st.session_state.pop("interrupt_payload", None)
    st.session_state["progress"] = []

    status = st.status("Talent Market Scout is working…", expanded=True)
    progress_area = st.empty()
    try:
        for chunk in graph.stream(payload, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                if node_name == "__interrupt__":
                    continue
                label = NODE_PROGRESS.get(node_name, node_name)
                st.session_state.progress.append(label)
                progress_area.markdown(
                    "\n".join(f"- {item}" for item in st.session_state.progress)
                )
                status.write(label)

            if "__interrupt__" in chunk and chunk["__interrupt__"]:
                interrupt_value = chunk["__interrupt__"][0].value
                st.session_state["interrupt_payload"] = interrupt_value
                st.session_state["phase"] = "clarify"
                status.update(
                    label="Paused — clarification required",
                    state="complete",
                    expanded=False,
                )
                snapshot = graph.get_state(config)
                st.session_state["state"] = snapshot.values
                return

        snapshot = graph.get_state(config)
        st.session_state["state"] = snapshot.values
        brief = snapshot.values.get("market_brief")
        if brief is None:
            st.session_state["phase"] = "error"
            st.session_state["error"] = (
                "The graph finished without producing a market brief. "
                "Check the run log for details."
            )
            status.update(label="Run finished without a report", state="error")
        else:
            st.session_state["phase"] = "done"
            status.update(label="Report ready", state="complete", expanded=False)
    except Exception as exc:  # surface the real failure, do not hide it
        st.session_state["phase"] = "error"
        st.session_state["error"] = f"{type(exc).__name__}: {exc}"
        st.session_state["traceback"] = traceback.format_exc()
        status.update(label="Run failed", state="error", expanded=True)
        st.exception(exc)


def render_clarification() -> None:
    payload = st.session_state.get("interrupt_payload") or {}
    questions = _as_questions(payload)
    st.subheader("A little more detail will improve the search")
    st.caption(
        "The LangGraph execution is paused at a checkpoint. Your answers resume the "
        "same thread — the graph does not restart."
    )

    with st.form("clarification_form"):
        answers: dict[str, str] = {}
        for question in questions:
            field = question.get("field", "other")
            question_id = question.get("id", field)
            answers[field] = st.text_input(
                question.get("question", "Please provide more detail"),
                key=f"answer_{question_id}",
                placeholder="Type your answer…",
            )
        st.caption(f"Thread: {st.session_state.thread_id}")
        submitted = st.form_submit_button("Continue report", type="primary")

    if submitted:
        non_empty = {key: value.strip() for key, value in answers.items() if value.strip()}
        st.session_state["phase"] = "running"
        run_graph(
            get_graph(),
            Command(resume=non_empty),
            resume=True,
        )
        # Re-render cleanly after resume (results, another question round, or error).
        st.rerun()


def render_sidebar_inputs() -> None:
    settings = get_settings()
    with st.sidebar:
        st.header("Hiring request")
        with st.form("hiring_request_form"):
            role = st.text_input("Job title *", placeholder="e.g. Data Analyst")
            location = st.text_input("Location *", placeholder="e.g. Bangalore, India")
            seniority = st.selectbox(
                "Seniority", ["Any", "Junior", "Mid-level", "Senior", "Lead"]
            )
            work_mode = st.selectbox(
                "Work arrangement", ["Any", "Remote", "Hybrid", "On-site"]
            )
            currency = st.selectbox(
                "Currency", ["Auto", "USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD"]
            )
            date_range_label = st.selectbox(
                "Date range",
                ["Last 30 days", "Last 14 days", "Last 60 days", "Last 90 days", "Any"],
            )
            submitted = st.form_submit_button(
                "Generate Market Report", type="primary", use_container_width=True
            )

        if submitted:
            if not role.strip() or not location.strip():
                st.error("Job title and location are required.")
            else:
                st.session_state["thread_id"] = make_thread_id()
                st.session_state["phase"] = "running"
                st.session_state.pop("state", None)
                st.session_state.pop("interrupt_payload", None)
                st.session_state.pop("error", None)
                date_map = {
                    "Last 14 days": 14,
                    "Last 30 days": 30,
                    "Last 60 days": 60,
                    "Last 90 days": 90,
                    "Any": None,
                }
                state = create_initial_state(
                    role=role,
                    location=location,
                    seniority=None if seniority == "Any" else seniority,
                    work_mode=(
                        None
                        if work_mode == "Any"
                        else ("on-site" if work_mode == "On-site" else work_mode.lower())
                    ),
                    currency=None if currency == "Auto" else currency,
                    date_range=date_map[date_range_label],
                    target_posting_count=settings.target_postings,
                )
                # Run in the main area after the sidebar closes (see main()).
                st.session_state["pending_payload"] = state

        st.divider()
        if not settings.has_adzuna_credentials:
            st.warning(
                "Adzuna credentials are not configured. The live API cannot return "
                "postings; the report will state this limitation instead of inventing data."
            )
        else:
            st.success("Adzuna API credentials detected.")
        if not settings.has_llm_credentials:
            st.info(
                "No LLM configured. The agent still runs with deterministic planning, "
                "skill extraction and report text."
            )


def render_metrics(brief: MarketBrief) -> None:
    comp = brief.compensation
    cols = st.columns(4)
    cols[0].metric("Relevant job postings", f"{brief.demand.total_postings:,}")
    cols[1].metric("Unique employers", f"{brief.demand.unique_employers:,}")
    cols[2].metric(
        f"Salary median ({comp.target_currency})",
        format_money(comp.median, comp.target_currency),
    )
    cols[3].metric(
        "Middle 50% salary",
        (
            f"{format_money(comp.p25, comp.target_currency)} – "
            f"{format_money(comp.p75, comp.target_currency)}"
            if comp.p25 is not None and comp.p75 is not None
            else "Not available"
        ),
    )
    cols2 = st.columns(4)
    cols2[0].metric("Salary disclosure", f"{comp.disclosure_rate:.0%}")
    cols2[1].metric("Salary sample", f"{comp.sample_size:,}")
    cols2[2].metric("Postings last 30 days", f"{brief.demand.postings_last_30_days:,}")
    cols2[3].metric("Hiring outlook", brief.hiring_outlook)


def render_results(brief: MarketBrief, state: dict[str, Any]) -> None:
    render_metrics(brief)

    st.markdown(
        f'<div class="outlook"><strong>Hiring outlook: {brief.hiring_outlook}</strong><br>'
        f"{brief.hiring_outlook_explanation}</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Market report")
        st.write(brief.summary)
        if brief.generation_method == "deterministic_fallback":
            st.caption(
                "Narrative generated deterministically (no LLM used). Calculated "
                "metrics are unaffected."
            )
    with right:
        st.subheader("Download")
        role_slug = _slug(brief.role)
        location_slug = _slug(brief.location)
        st.download_button(
            "Download JSON",
            data=brief_to_json(brief),
            file_name=f"talent-market-{role_slug}-{location_slug}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "Download Markdown",
            data=brief_to_markdown(brief),
            file_name=f"talent-market-{role_slug}-{location_slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.caption(f"Generated: {brief.generated_at}")
        st.caption(f"Method: {brief.generation_method.replace('_', ' ')}")

    st.divider()
    skills_col, salary_col = st.columns(2)
    with skills_col:
        st.subheader("Most requested skills")
        if brief.top_skills:
            chart_data = {
                skill.skill: skill.posting_count for skill in brief.top_skills[:10]
            }
            st.bar_chart(chart_data, color=PURPLE, horizontal=True)
            st.dataframe(
                [
                    {
                        "Skill": skill.skill,
                        "Postings": skill.posting_count,
                        "Share": f"{skill.share:.0%}",
                    }
                    for skill in brief.top_skills
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No skills were identified in the analysed posting text.")

    with salary_col:
        st.subheader("Salary distribution")
        analysis = state.get("analysis_results")
        histogram = getattr(getattr(analysis, "compensation", None), "histogram", None)
        if histogram and brief.compensation.sample_size >= 5:
            st.bar_chart(
                {bucket.label: bucket.count for bucket in histogram}, color=PURPLE
            )
            st.caption(
                f"{brief.compensation.sample_size} usable disclosed salary "
                f"observation(s), annualized to {brief.compensation.target_currency}."
            )
        else:
            st.info(
                "Not enough disclosed salary data for a distribution chart. "
                "Missing salary values are not estimated."
            )
        if brief.demand.top_employers:
            st.caption("Most active employers")
            st.write(
                ", ".join(
                    f"{item.employer} ({item.posting_count})"
                    for item in brief.demand.top_employers
                )
            )

    st.divider()
    st.subheader("Insights")
    if brief.insights:
        for insight in brief.insights:
            st.markdown(
                f"**{insight.finding}**  \n"
                f"Confidence: {_confidence_markdown(insight.confidence)} · "
                f"{insight.supporting_posting_count} supporting posting(s)  \n"
                f"{insight.explanation}",
                unsafe_allow_html=True,
            )
            st.write("")
    else:
        st.info("No evidence-backed insights could be generated.")

    st.subheader("Recommendations")
    for recommendation in brief.recommendations:
        st.markdown(f"**{recommendation.action}**")
        st.markdown(
            f"- Suggested job title: **{recommendation.suggested_job_title}**\n"
            f"- Suggested salary band: **{recommendation.suggested_salary_band}**\n"
            f"- Skills to prioritise: {', '.join(recommendation.skills_to_prioritize) or 'None identified'}\n"
            f"- Rationale: {recommendation.rationale}"
        )

    with st.expander("Data limitations", expanded=False):
        for limitation in brief.data_limitations:
            st.write(f"- {limitation}")

    with st.expander("Methodology and run notes", expanded=False):
        for note in brief.run_notes:
            st.write(f"- {note}")

    with st.expander(f"Source postings ({len(brief.evidence)})", expanded=False):
        if brief.evidence:
            st.dataframe(
                [
                    {
                        "Title": item.title,
                        "Company": item.company,
                        "Location": item.location,
                        "Posted": item.posted_date or "",
                        "URL": item.url,
                    }
                    for item in brief.evidence
                ],
                hide_index=True,
                use_container_width=True,
                column_config={
                    "URL": st.column_config.LinkColumn("Source URL", display_text="Open posting")
                },
            )
        else:
            st.info("No source postings were available.")

    errors = state.get("errors") or []
    if errors:
        st.error("Some steps reported issues:")
        for error in errors:
            st.write(f"- {error}")


def main() -> None:
    st.markdown(
        '<div class="scout-header"><h1>Talent Market Scout</h1>'
        '<p class="scout-subtitle">AI-powered talent market intelligence</p></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Enter a role and location. The agent checks clarity, plans a live job search, "
        "fetches Adzuna postings, removes duplicates and builds an evidence-backed report."
    )
    render_sidebar_inputs()

    phase = st.session_state.get("phase", "idle")
    state = st.session_state.get("state") or {}

    pending = st.session_state.pop("pending_payload", None)
    if pending is not None:
        run_graph(get_graph(), pending)
        phase = st.session_state.get("phase", "idle")
        state = st.session_state.get("state") or {}

    if phase == "clarify":
        render_clarification()
        phase = st.session_state.get("phase", "idle")
        state = st.session_state.get("state") or {}
        if phase == "clarify":
            return

    if phase == "error":
        st.error(st.session_state.get("error", "The run failed."))
        with st.expander("Error details", expanded=False):
            st.code(st.session_state.get("traceback", "No traceback recorded."))
        return

    if phase == "done":
        brief = state.get("market_brief")
        if isinstance(brief, dict):
            try:
                brief = MarketBrief.model_validate(brief)
            except Exception:
                brief = None
        if isinstance(brief, MarketBrief):
            render_results(brief, state)
        else:
            st.error("The market brief was not a valid MarketBrief object.")
        return

    if phase == "idle":
        st.info(
            "Use the form in the sidebar to start. Clarity questions appear here if the "
            "request is too broad."
        )
    elif phase == "running":
        st.info("The agent is running. If this message persists, submit the form again.")


if __name__ == "__main__":
    main()
