"""Generate the two documented sample runs.

IMPORTANT: The build environment had no Adzuna credentials, so these samples use
a clearly labelled simulated fixture. The graph, interruption, analysis and
report code paths are real; only the jobs API responses are fixtures. Do not
present these numbers as live market evidence.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.types import Command

import agent.nodes as nodes
from agent.graph import build_graph, create_memory_saver
from agent.schemas import MarketBrief
from agent.state import create_initial_state, graph_config
from services.briefing import brief_to_markdown

HERE = Path(__file__).parent
NOTICE = (
    "SIMULATED FIXTURE — Adzuna credentials were unavailable when this sample was "
    "generated. The job postings below are synthetic and must not be presented as "
    "real market evidence. The LangGraph workflow, analysis calculations and report "
    "format are real."
)


class FakeJobsTool:
    def __init__(self, postings: list[dict]) -> None:
        self.postings = postings
        self.calls: list[dict] = []

    def invoke(self, args: dict) -> dict:
        self.calls.append(dict(args))
        return {
            "ok": True,
            "postings": list(self.postings),
            "count": len(self.postings),
        }


def posting(
    index: int,
    *,
    title: str,
    company: str,
    location: str,
    currency: str,
    low: int | None,
    high: int | None,
    description: str,
    created: str,
) -> dict:
    return {
        "id": f"sample-{title.lower().replace(' ', '-')}-{index}",
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "url": f"https://example.com/sample-jobs/{index}",
        "created": created,
        "salary_min": low,
        "salary_max": high,
        "salary_period": "annual",
        "salary_is_predicted": False,
        "currency": currency,
        "category": "Sample",
        "contract_type": "permanent",
        "source": "simulated_fixture",
    }


CLEAR_POSTINGS = [
    posting(
        1,
        title="Data Analyst",
        company="Northstar Retail",
        location="Bangalore, India",
        currency="INR",
        low=1_000_000,
        high=1_300_000,
        description=(
            "Build dashboards in Tableau, write SQL queries, analyse customer data "
            "with Python and present insights to business stakeholders. Strong "
            "communication and Excel skills required."
        ),
        created="2026-12-10T08:00:00Z",
    ),
    posting(
        2,
        title="Data Analyst",
        company="Orbit Fintech",
        location="Bangalore, India",
        currency="INR",
        low=1_200_000,
        high=1_500_000,
        description=(
            "SQL, Python and Power BI are central to this role. Partner with product "
            "teams, define KPIs and communicate findings clearly."
        ),
        created="2026-12-09T09:30:00Z",
    ),
    posting(
        3,
        title="Business Data Analyst",
        company="Lumen Health",
        location="Bangalore, India",
        currency="INR",
        low=1_400_000,
        high=1_700_000,
        description=(
            "Analyse clinical operations data using SQL and Excel. Build Tableau "
            "dashboards and support stakeholder decisions with clear communication."
        ),
        created="2026-12-08T11:00:00Z",
    ),
    posting(
        4,
        title="Data Analyst",
        company="Vertex Mobility",
        location="Bangalore, India",
        currency="INR",
        low=1_600_000,
        high=2_000_000,
        description=(
            "Advanced SQL, Python, statistics and experimentation. Experience with "
            "Tableau or Power BI and strong problem solving."
        ),
        created="2026-12-07T12:00:00Z",
    ),
    posting(
        5,
        title="Analytics Analyst",
        company="Saffron Commerce",
        location="Bangalore, India",
        currency="INR",
        low=1_100_000,
        high=1_300_000,
        description=(
            "Use SQL and Excel to analyse sales performance. Build Power BI reports "
            "and communicate recommendations to category managers."
        ),
        created="2026-12-06T07:45:00Z",
    ),
    posting(
        6,
        title="Data Analyst",
        company="Bluewave Media",
        location="Bangalore, India",
        currency="INR",
        low=None,
        high=None,
        description=(
            "Python, SQL, data visualisation and stakeholder communication. Salary "
            "not disclosed in the advert."
        ),
        created="2026-12-05T10:15:00Z",
    ),
    posting(
        7,
        title="Data Analyst",
        company="Kite Logistics",
        location="Bangalore, India",
        currency="INR",
        low=900_000,
        high=1_100_000,
        description=(
            "SQL, Excel, Tableau and operational reporting. Work with supply-chain "
            "stakeholders and present weekly insights."
        ),
        created="2026-12-04T14:00:00Z",
    ),
    posting(
        8,
        title="Business Intelligence Analyst",
        company="Aster Energy",
        location="Bangalore, India",
        currency="INR",
        low=1_300_000,
        high=1_600_000,
        description=(
            "Power BI, SQL, data modelling and communication. Build self-service "
            "dashboards for finance and operations teams."
        ),
        created="2026-12-03T08:30:00Z",
    ),
    posting(
        9,
        title="Data Analyst",
        company="Cedar Education",
        location="Bangalore, India",
        currency="INR",
        low=1_000_000,
        high=1_200_000,
        description=(
            "Analyse student outcomes with SQL, Python and Excel. Tableau dashboarding "
            "and clear written communication."
        ),
        created="2026-12-02T16:20:00Z",
    ),
    posting(
        10,
        title="Data Analyst",
        company="Mint Payments",
        location="Bangalore, India",
        currency="INR",
        low=1_500_000,
        high=1_900_000,
        description=(
            "Python, SQL, statistics and A/B testing. Build Tableau dashboards and "
            "present experiment results to product leaders."
        ),
        created="2026-12-01T09:00:00Z",
    ),
    posting(
        11,
        title="Data Analyst",
        company="Harbour Travel",
        location="Bangalore, India",
        currency="INR",
        low=None,
        high=None,
        description=(
            "SQL, Excel, Power BI and stakeholder management. Salary is negotiable "
            "and not stated."
        ),
        created="2026-11-30T13:10:00Z",
    ),
    posting(
        12,
        title="Data Analyst",
        company="Pine Labs",
        location="Bangalore, India",
        currency="INR",
        low=1_200_000,
        high=1_400_000,
        description=(
            "SQL, Python, data visualisation, communication and attention to detail. "
            "Support product and growth teams."
        ),
        created="2026-11-29T08:00:00Z",
    ),
]

BACKEND_POSTINGS = [
    posting(
        index,
        title="Backend Engineer",
        company=company,
        location="Austin, Texas",
        currency="USD",
        low=low,
        high=high,
        description=(
            "Design and build backend services with Python, PostgreSQL, REST APIs and "
            "AWS. Docker and Kubernetes experience preferred. Collaborate with product "
            "and communicate technical decisions clearly."
        ),
        created=f"2026-12-{10 - index:02d}T09:00:00Z",
    )
    for index, (company, low, high) in enumerate(
        [
            ("Longhorn Systems", 120_000, 150_000),
            ("Bluebonnet Cloud", 130_000, 165_000),
            ("Austin Data Works", 140_000, 180_000),
            ("Hill Country Tech", 115_000, 145_000),
            ("Capitol Platforms", 150_000, 190_000),
            ("River City Software", 125_000, 155_000),
            ("Lone Star Fintech", 135_000, 170_000),
            ("Colorado River Labs", 145_000, 185_000),
            ("Bat City AI", 155_000, 200_000),
            ("Congress Avenue Labs", 128_000, 160_000),
        ],
        start=1,
    )
]


def _save_run(
    name: str,
    *,
    input_state: dict,
    brief: MarketBrief,
    state: dict,
    clarification: dict,
) -> None:
    request_doc = {
        "sample_notice": NOTICE,
        "input": input_state,
        "clarification": clarification,
    }
    (HERE / f"{name}_request.json").write_text(
        json.dumps(request_doc, indent=2), encoding="utf-8"
    )

    report_doc = {
        "sample_notice": NOTICE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": input_state,
        "clarification": clarification,
        "report": json.loads(brief.model_dump_json()),
    }
    (HERE / f"{name}_report.json").write_text(
        json.dumps(report_doc, indent=2), encoding="utf-8"
    )

    request_md = [
        f"# Sample run — {name.title()} request (SIMULATED)",
        "",
        f"> **{NOTICE}**",
        "",
        "## Input",
        "",
        "```json",
        json.dumps(input_state, indent=2),
        "```",
        "",
        "## Clarification",
        "",
    ]
    if clarification["required"]:
        request_md.append("The graph paused with these questions:")
        for question in clarification["questions"]:
            request_md.append(f"- {question['question']}")
        request_md.extend(
            [
                "",
                "Answers supplied via `Command(resume=...)` on the same thread:",
                "",
                "```json",
                json.dumps(clarification["answers"], indent=2),
                "```",
            ]
        )
    else:
        request_md.append("No clarification was required; the graph proceeded directly.")
    request_md.extend(
        [
            "",
            "## Run log",
            "",
            *[f"- {note}" for note in state.get("run_notes", [])],
            "",
            "## Report",
            "",
            brief_to_markdown(brief),
            "",
        ]
    )
    (HERE / f"{name}_request.md").write_text("\n".join(request_md), encoding="utf-8")

    report_md = "\n".join(
        [
            f"# Sample report — {name.title()} request (SIMULATED)",
            "",
            f"> **{NOTICE}**",
            "",
            brief_to_markdown(brief),
            "",
        ]
    )
    (HERE / f"{name}_report.md").write_text(report_md, encoding="utf-8")


def main() -> None:
    graph = build_graph(create_memory_saver())

    # ------------------------------------------------------------------
    # Sample 1: clear request — no interruption
    # ------------------------------------------------------------------
    nodes.search_jobs = FakeJobsTool(CLEAR_POSTINGS)
    clear_config = graph_config("sample-clear")
    clear_input = {
        "role": "Data Analyst",
        "location": "Bangalore, India",
        "seniority": None,
        "work_mode": None,
        "currency": "INR",
        "date_range": 30,
    }
    result = graph.invoke(
        create_initial_state(**clear_input, target_posting_count=10), clear_config
    )
    if "__interrupt__" in result:
        raise RuntimeError("Clear sample unexpectedly required clarification.")
    clear_state = graph.get_state(clear_config).values
    clear_brief = clear_state["market_brief"]
    _save_run(
        "clear",
        input_state=clear_input,
        brief=clear_brief,
        state=clear_state,
        clarification={"required": False, "questions": [], "answers": {}},
    )
    print(f"Clear sample: {clear_brief.demand.total_postings} postings, "
          f"{clear_brief.compensation.sample_size} salary observations.")

    # ------------------------------------------------------------------
    # Sample 2: ambiguous request — real interrupt then resume
    # ------------------------------------------------------------------
    nodes.search_jobs = FakeJobsTool(BACKEND_POSTINGS)
    ambiguous_config = graph_config("sample-ambiguous")
    ambiguous_input = {
        "role": "Engineer",
        "location": "Texas",
        "seniority": None,
        "work_mode": None,
        "currency": None,
        "date_range": 30,
    }
    result = graph.invoke(
        create_initial_state(**ambiguous_input, target_posting_count=10),
        ambiguous_config,
    )
    if "__interrupt__" not in result:
        raise RuntimeError("Ambiguous sample did not interrupt.")
    payload = result["__interrupt__"][0].value
    questions = payload["questions"]
    answers = {"role": "Backend Engineer", "location": "Austin, Texas"}
    graph.invoke(Command(resume=answers), ambiguous_config)
    ambiguous_state = graph.get_state(ambiguous_config).values
    ambiguous_brief = ambiguous_state["market_brief"]
    _save_run(
        "ambiguous",
        input_state=ambiguous_input,
        brief=ambiguous_brief,
        state=ambiguous_state,
        clarification={
            "required": True,
            "questions": questions,
            "answers": answers,
            "resumed_thread_id": "sample-ambiguous",
        },
    )
    print(
        f"Ambiguous sample: {len(questions)} questions, "
        f"{ambiguous_brief.demand.total_postings} postings after resume."
    )


if __name__ == "__main__":
    main()
