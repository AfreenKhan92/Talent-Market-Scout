"""LangGraph nodes for Talent Market Scout.

Each node updates only the state fields it owns. The clarification node uses
``interrupt()`` and the graph resumes from the same MemorySaver checkpoint when
the UI sends ``Command(resume=answers)``.
"""

from __future__ import annotations

import re
from typing import Any

from langgraph.types import interrupt

from agent.prompts import (
    CLARITY_HUMAN,
    CLARITY_SYSTEM,
    PLANNER_HUMAN,
    PLANNER_SYSTEM,
)
from agent.schemas import (
    ClarityAssessment,
    ClarificationQuestion,
    SearchPlan,
    SearchQuery,
)
from agent.state import ScoutState
from services.analysis import analyze_market as run_market_analysis
from services.analysis import filter_relevant_postings
from services.briefing import generate_market_brief
from services.deduplication import deduplicate_postings
from tools.jobs_api import search_jobs
from utils.config import (
    get_llm_or_none,
    get_settings,
    infer_country,
    infer_currency,
)

MAX_BROADEN_RETRIES = 2
MAX_CLARIFICATION_ROUNDS = 2

GENERIC_ROLES = {
    "accountant",
    "administrator",
    "analyst",
    "architect",
    "associate",
    "consultant",
    "coordinator",
    "designer",
    "developer",
    "director",
    "engineer",
    "executive",
    "marketer",
    "manager",
    "officer",
    "programmer",
    "recruiter",
    "scientist",
    "specialist",
    "technician",
}

BROAD_LOCATIONS = {
    "anywhere",
    "asia",
    "australia",
    "brazil",
    "california",
    "canada",
    "china",
    "colorado",
    "europe",
    "florida",
    "france",
    "germany",
    "global",
    "india",
    "italy",
    "karnataka",
    "maharashtra",
    "mexico",
    "middle east",
    "netherlands",
    "new jersey",
    "new york",
    "north america",
    "ontario",
    "pennsylvania",
    "poland",
    "remote",
    "singapore",
    "south africa",
    "spain",
    "tamil nadu",
    "telangana",
    "texas",
    "uk",
    "united kingdom",
    "united states",
    "usa",
    "washington",
    "worldwide",
}

SENIORITY_PREFIXES = ("senior", "junior", "lead", "principal", "staff", "mid-level", "mid level")


def _llm(temperature: float = 0.0, max_tokens: int = 1500) -> Any | None:
    return get_llm_or_none(temperature=temperature, max_tokens=max_tokens)


def _adzuna_where(location: str) -> str:
    """Use the city/metro part of a free-text location for the API query."""
    return location.split(",")[0].strip()


def _is_generic_role(role: str) -> bool:
    tokens = [
        token
        for token in re.findall(r"[a-z0-9+#.]+", role.lower())
        if token not in {"and", "the", "for", "a", "an"}
    ]
    if not tokens:
        return True
    if len(tokens) == 1 and tokens[0] in GENERIC_ROLES:
        return True
    return len(tokens) == 1 and len(tokens[0]) < 3


def _is_broad_location(location: str) -> bool:
    text = re.sub(r"\s+", " ", location.lower().strip())
    if not text or len(text) < 3:
        return True
    if infer_country(text) is None:
        return True
    if text in BROAD_LOCATIONS:
        return True
    if text in {"remote", "remote only", "work from home"}:
        return True
    return False


def _role_examples() -> str:
    return "Backend Engineer, Data Engineer, Mechanical Engineer"


def _location_examples(location: str) -> str:
    country = infer_country(location)
    if country == "in":
        return "Bangalore, Mumbai, Pune, Hyderabad"
    if country == "us":
        return "Austin, Dallas, Houston"
    if country == "gb":
        return "London, Manchester, Edinburgh"
    if country == "ca":
        return "Toronto, Vancouver, Montreal"
    if country == "au":
        return "Sydney, Melbourne, Brisbane"
    return "a city and country (for example, Bangalore, India or Austin, United States)"


def assess_request_clarity(
    *,
    role: str,
    location: str,
    seniority: str | None,
    work_mode: str | None,
) -> tuple[bool, list[ClarificationQuestion], list[str]]:
    """Deterministic clarity rules used as the reliable base for routing."""
    questions: list[ClarificationQuestion] = []
    reasons: list[str] = []

    if not role.strip():
        questions.append(
            ClarificationQuestion(
                id="q-role",
                field="role",
                question="Which job title should I research?",
            )
        )
        reasons.append("Job title is missing.")
    elif _is_generic_role(role):
        questions.append(
            ClarificationQuestion(
                id="q-role",
                field="role",
                question=(
                    f"What specific {role.strip()} discipline are you hiring for? "
                    f"For example: {_role_examples()}."
                ),
            )
        )
        reasons.append(f"The job title '{role}' is too broad for a focused search.")

    if not location.strip():
        questions.append(
            ClarificationQuestion(
                id="q-location",
                field="location",
                question="Which city and country should I search?",
            )
        )
        reasons.append("Location is missing.")
    elif _is_broad_location(location):
        if "remote" in location.lower() and infer_country(location) is None:
            question = (
                "Which country should I search for this remote role? "
                "For example: India, United States, United Kingdom."
            )
        else:
            question = (
                f"Which city or metro area should I search near {location.strip()}? "
                f"For example: {_location_examples(location)}."
            )
        questions.append(
            ClarificationQuestion(
                id="q-location",
                field="location",
                question=question,
            )
        )
        reasons.append(
            f"The location '{location}' is too broad or does not identify a country."
        )

    if work_mode and not location.strip():
        reasons.append("Work mode was provided but location is missing.")

    return bool(questions), questions[:3], reasons


def _review_clarity_with_llm(
    state: ScoutState,
    questions: list[ClarificationQuestion],
    reasons: list[str],
) -> tuple[list[ClarificationQuestion], list[str]]:
    """Let the LLM refine an already-ambiguous request (best effort).

    Deterministic questions remain authoritative for state updates. LLM
    questions are only added when they map to a role/location field that is not
    already covered; optional preferences never block the graph.
    """
    llm = _llm()
    if llm is None:
        return questions, reasons
    try:
        structured = llm.with_structured_output(ClarityAssessment)
        assessment = structured.invoke(
            [
                ("system", CLARITY_SYSTEM),
                (
                    "human",
                    CLARITY_HUMAN.format(
                        role=state.get("role", ""),
                        location=state.get("location", ""),
                        seniority=state.get("seniority") or "not specified",
                        work_mode=state.get("work_mode") or "not specified",
                    ),
                ),
            ]
        )
        if not isinstance(assessment, ClarityAssessment):
            assessment = ClarityAssessment.model_validate(assessment)
    except Exception as exc:
        return questions, reasons + [
            f"LLM clarity review was unavailable ({type(exc).__name__}); "
            "deterministic clarity checks were used."
        ]

    covered_fields = {question.field for question in questions}
    for text in assessment.questions[:3]:
        lowered = text.lower()
        field = None
        if any(word in lowered for word in ("title", "role", "discipline", "engineer", "developer")):
            field = "role"
        elif any(word in lowered for word in ("city", "location", "metro", "country", "region")):
            field = "location"
        if field is None or field in covered_fields:
            continue
        questions.append(
            ClarificationQuestion(
                id=f"q-llm-{len(questions) + 1}",
                field=field,
                question=text.strip(),
            )
        )
        covered_fields.add(field)
        if len(questions) >= 3:
            break

    merged_reasons = list(reasons)
    for reason in assessment.reasons[:2]:
        cleaned = reason.strip()
        if cleaned and cleaned not in merged_reasons:
            merged_reasons.append(cleaned)
    return questions, merged_reasons


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def intake_request(state: ScoutState) -> dict:
    """Normalize the user input and set run defaults."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    work_mode = (state.get("work_mode") or "").strip().lower() or None
    if work_mode == "onsite":
        work_mode = "on-site"

    target = state.get("target_posting_count") or get_settings().target_postings
    notes = [
        f"Request received: role='{role or 'missing'}', location='{location or 'missing'}', "
        f"seniority='{state.get('seniority') or 'any'}', work_mode='{work_mode or 'any'}'."
    ]
    return {
        "role": role,
        "location": location,
        "work_mode": work_mode,
        "target_posting_count": target,
        "clarification_questions": [],
        "clarification_answers": state.get("clarification_answers") or {},
        "clarification_rounds": state.get("clarification_rounds") or 0,
        "needs_clarification": False,
        "search_plan": None,
        "retry_count": 0,
        "duplicate_count": 0,
        "fetched_attempts": 0,
        "api_unavailable": False,
        "relevant_unique_count": 0,
        "posting_count_sufficient": False,
        "run_notes": notes,
    }


def check_clarity(state: ScoutState) -> dict:
    """Decide whether the request needs human clarification."""
    needs, questions, reasons = assess_request_clarity(
        role=state.get("role", ""),
        location=state.get("location", ""),
        seniority=state.get("seniority"),
        work_mode=state.get("work_mode"),
    )
    if needs:
        questions, reasons = _review_clarity_with_llm(state, questions, reasons)

    note = (
        "Clarity check: clarification required."
        if needs
        else "Clarity check: request is specific enough; no clarification required."
    )
    return {
        "needs_clarification": needs,
        "clarification_questions": questions,
        "clarity_reasons": reasons,
        "run_notes": [note],
    }


def _normalize_answers(
    raw: Any, questions: list[ClarificationQuestion]
) -> dict[str, str]:
    """Accept a field->answer dict, an id->answer dict, or a positional list."""
    model_questions = [
        question
        if isinstance(question, ClarificationQuestion)
        else ClarificationQuestion.model_validate(question)
        for question in questions
    ]
    if isinstance(raw, dict):
        if isinstance(raw.get("answers"), dict):
            raw = raw["answers"]
        answers: dict[str, str] = {}
        for question in model_questions:
            value = raw.get(question.field)
            if value is None:
                value = raw.get(question.id)
            if value is not None and str(value).strip():
                answers[question.field] = str(value).strip()
        return answers
    if isinstance(raw, list):
        answers = {}
        for question, value in zip(model_questions, raw):
            if str(value).strip():
                answers[question.field] = str(value).strip()
        return answers
    return {}


def _apply_answers(state: ScoutState, answers: dict[str, str]) -> dict:
    """Map clarification answers back onto typed state fields."""
    updates: dict[str, Any] = {}
    role = state.get("role", "")
    location = state.get("location", "")

    for field, answer in answers.items():
        if field == "role":
            role = answer
            updates["role"] = role
        elif field == "location":
            location = answer
            updates["location"] = location
        elif field == "seniority":
            lowered = answer.lower()
            mapping = {
                "junior": "Junior",
                "entry": "Junior",
                "graduate": "Junior",
                "mid": "Mid-level",
                "mid-level": "Mid-level",
                "senior": "Senior",
                "lead": "Lead",
                "principal": "Lead",
            }
            updates["seniority"] = next(
                (value for key, value in mapping.items() if key in lowered), answer
            )
        elif field == "work_mode":
            lowered = answer.lower()
            if "remote" in lowered:
                updates["work_mode"] = "remote"
            elif "hybrid" in lowered:
                updates["work_mode"] = "hybrid"
            elif "site" in lowered or "office" in lowered:
                updates["work_mode"] = "on-site"
            else:
                updates["work_mode"] = lowered
        elif field == "currency":
            code = re.search(r"\b([A-Za-z]{3})\b", answer)
            updates["currency"] = code.group(1).upper() if code else answer.upper()
        elif field == "date_range":
            digits = re.search(r"\d+", answer)
            if digits:
                updates["date_range"] = int(digits.group(0))
    return updates


def clarify_request(state: ScoutState) -> dict:
    """Pause the graph with questions, then merge the resumed answers.

    ``interrupt`` raises on the first pass. On ``Command(resume=...)`` the same
    node re-executes, ``interrupt`` returns the answers, and execution continues
    from this checkpoint. The thread is never restarted.
    """
    questions = state.get("clarification_questions") or []
    if not questions:
        return {
            "needs_clarification": False,
            "run_notes": ["Clarification was requested but no questions were generated."],
        }

    payload = {
        "type": "clarification_required",
        "questions": [
            question.model_dump() if hasattr(question, "model_dump") else dict(question)
            for question in questions
        ],
        "context": {
            "role": state.get("role", ""),
            "location": state.get("location", ""),
        },
    }
    answers = _normalize_answers(interrupt(payload), questions)
    updates = _apply_answers(state, answers)
    rounds = (state.get("clarification_rounds") or 0) + 1

    merged_answers = dict(state.get("clarification_answers") or {})
    merged_answers.update(answers)
    updates.update(
        {
            "clarification_answers": merged_answers,
            "clarification_rounds": rounds,
            "needs_clarification": False,
            "run_notes": [
                f"Clarification round {rounds} resumed with "
                f"{len(answers)} answer(s) for field(s): "
                f"{', '.join(sorted(answers)) or 'none'}."
            ],
        }
    )
    return updates


def _title_variants(role: str, *, broad: bool = False) -> list[str]:
    """Deterministic alternative titles for search broadening."""
    base = re.sub(r"\s+", " ", role.strip())
    variants: list[str] = [base]

    def add(value: str) -> None:
        value = re.sub(r"\s+", " ", value).strip(" ,-")
        if value and value.lower() not in {item.lower() for item in variants}:
            variants.append(value)

    lowered = base.lower()
    for prefix in SENIORITY_PREFIXES:
        if lowered.startswith(prefix + " "):
            add(base[len(prefix) :].strip())

    add(re.sub(r"\bdeveloper\b", "Engineer", base, flags=re.IGNORECASE))
    add(re.sub(r"\bengineer\b", "Developer", base, flags=re.IGNORECASE))
    add(re.sub(r"\bbackend\b", "Back End", base, flags=re.IGNORECASE))
    add(re.sub(r"\bfrontend\b", "Front End", base, flags=re.IGNORECASE))
    add(re.sub(r"\bBack End\b", "Backend", base, flags=re.IGNORECASE))

    if "data analyst" in lowered:
        add("Business Data Analyst")
        add("Analytics Analyst")
        add("Data Analytics Specialist")
    if "devops" in lowered:
        add("Site Reliability Engineer")
        add("Platform Engineer")
    if "product manager" in lowered:
        add("Product Owner")
    if "software engineer" in lowered:
        add("Software Developer")
        add("Application Developer")
    if "full stack" in lowered or "fullstack" in lowered:
        add("Full Stack Developer")
        add("Full Stack Engineer")
    if "machine learning" in lowered:
        add("ML Engineer")
        add("AI Engineer")

    if broad:
        add(f"{base} Specialist")
        add(f"{base} Consultant")
    return variants[:10]


def _query_for(
    *,
    query: str,
    location: str,
    country: str,
    pages: int,
    max_days_old: int | None,
) -> SearchQuery:
    settings = get_settings()
    return SearchQuery(
        query=query[:120],
        location=_adzuna_where(location) or location,
        country=country,
        pages=max(1, min(pages, 10)),
        results_per_page=max(1, min(settings.jobs_results_per_page, 50)),
        max_days_old=max_days_old,
    )


def _fallback_search_plan(state: ScoutState) -> SearchPlan:
    role = state.get("role", "")
    location = state.get("location", "")
    country = infer_country(location) or ""
    target = state.get("target_posting_count") or get_settings().target_postings
    days = state.get("date_range")
    work_mode = state.get("work_mode")
    query_suffix = " remote" if work_mode == "remote" else ""

    queries: list[SearchQuery] = []
    if country:
        variants = _title_variants(role)
        primary = _query_for(
            query=variants[0] + query_suffix,
            location=location,
            country=country,
            pages=get_settings().jobs_max_pages,
            max_days_old=days,
        )
        queries.append(primary)
        for variant in variants[1:4]:
            queries.append(
                _query_for(
                    query=variant + query_suffix,
                    location=location,
                    country=country,
                    pages=1,
                    max_days_old=days,
                )
            )
    return SearchPlan(
        role=role,
        location=location,
        country=country,
        queries=queries,
        target_postings=target,
        rationale=(
            "Deterministic plan using the requested title plus equivalent titles."
            if country
            else "No Adzuna country could be inferred for the location."
        ),
        created_by="deterministic_fallback",
    )


def _plan_from_llm_tool_calls(state: ScoutState) -> tuple[SearchPlan | None, str | None]:
    """Bind the jobs tool to the LLM and read its proposed tool calls."""
    llm = _llm(max_tokens=800)
    if llm is None:
        return None, "LLM is not configured."

    role = state.get("role", "")
    location = state.get("location", "")
    country = infer_country(location)
    if not country:
        return None, "No Adzuna country could be inferred."

    try:
        bound = llm.bind_tools([search_jobs])
        message = bound.invoke(
            [
                ("system", PLANNER_SYSTEM),
                (
                    "human",
                    PLANNER_HUMAN.format(
                        role=role,
                        location=location,
                        country=country,
                        seniority=state.get("seniority") or "any",
                        work_mode=state.get("work_mode") or "any",
                        date_range=state.get("date_range") or "any",
                        target_postings=state.get("target_posting_count") or 30,
                    ),
                ),
            ]
        )
    except Exception as exc:
        return None, f"LLM planner failed: {type(exc).__name__}."

    tool_calls = getattr(message, "tool_calls", None) or []
    queries: list[SearchQuery] = []
    seen: set[str] = set()
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") != "search_jobs":
            continue
        args = call.get("args") or {}
        if not isinstance(args, dict):
            continue
        query = str(args.get("query") or "").strip()
        if not query:
            continue
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            queries.append(
                _query_for(
                    query=query,
                    location=location,
                    country=country,
                    pages=1,
                    max_days_old=state.get("date_range"),
                )
            )
        except Exception:
            continue

    if not queries:
        return None, "LLM returned no usable search_jobs tool calls."

    # Always include the user's own title so the model cannot silently drift.
    variants = _title_variants(role)
    primary_query = variants[0] + (" remote" if state.get("work_mode") == "remote" else "")
    if primary_query.lower() not in seen:
        queries.insert(
            0,
            _query_for(
                query=primary_query,
                location=location,
                country=country,
                pages=get_settings().jobs_max_pages,
                max_days_old=state.get("date_range"),
            ),
        )

    target = state.get("target_posting_count") or get_settings().target_postings
    return (
        SearchPlan(
            role=role,
            location=location,
            country=country,
            queries=queries[:5],
            target_postings=target,
            rationale=(
                f"LLM issued {len(tool_calls)} search_jobs tool call(s); the graph "
                "executes the validated queries."
            ),
            created_by="llm_tool_call",
        ),
        None,
    )


def create_search_plan(state: ScoutState) -> dict:
    """Create the Adzuna search plan, using the LLM's bound tool calls."""
    plan, error = _plan_from_llm_tool_calls(state)
    notes: list[str] = []
    if plan is None:
        plan = _fallback_search_plan(state)
        if error:
            notes.append(f"{error} Deterministic search plan used.")
    else:
        notes.append(
            f"Search plan created from LLM tool calls with {len(plan.queries)} query/queries."
        )

    if not plan.country:
        notes.append(
            "Search cannot run because no supported Adzuna country was identified. "
            "Clarification should provide a city and country."
        )
    return {"search_plan": plan, "run_notes": notes}


def fetch_job_postings(state: ScoutState) -> dict:
    """Execute the plan through the LangChain jobs tool and deduplicate results."""
    plan_value = state.get("search_plan")
    if not plan_value:
        return {
            "errors": ["No search plan was available; no postings were fetched."],
            "api_unavailable": True,
            "run_notes": ["Fetch skipped: missing search plan."],
        }
    plan = (
        plan_value
        if isinstance(plan_value, SearchPlan)
        else SearchPlan.model_validate(plan_value)
    )
    if not plan.queries:
        return {
            "errors": [
                "No Adzuna search could be run because the location did not map to a "
                "supported country. Add a city and country and try again."
            ],
            "api_unavailable": True,
            "unique_postings": [],
            "run_notes": ["Fetch skipped: no valid queries."],
        }

    new_postings: list[dict] = []
    errors: list[str] = []
    success = 0
    for query in plan.queries:
        for page in range(1, query.pages + 1):
            result = search_jobs.invoke(
                {
                    "query": query.query,
                    "location": query.location,
                    "country": query.country,
                    "page": page,
                    "results_per_page": query.results_per_page,
                    "max_days_old": query.max_days_old,
                }
            )
            if not isinstance(result, dict):
                errors.append("The jobs tool returned an unexpected response.")
                continue
            if not result.get("ok"):
                message = str(result.get("error") or "Unknown jobs API error.")
                if message not in errors:
                    errors.append(message)
                continue
            success += 1
            page_postings = result.get("postings") or []
            new_postings.extend(page_postings)
            if len(page_postings) < query.results_per_page:
                break

    existing = state.get("unique_postings") or []
    dedupe = deduplicate_postings(existing + new_postings)
    api_unavailable = success == 0 and bool(errors)

    notes = [
        f"Fetched {len(new_postings)} posting(s) from {success} successful API call(s); "
        f"{dedupe.duplicate_count} duplicate(s) removed cumulatively."
    ]
    if api_unavailable:
        notes.append("All jobs API calls failed; no live postings were added.")
    return {
        "raw_postings": new_postings,
        "unique_postings": dedupe.unique_postings,
        "duplicate_count": (state.get("duplicate_count") or 0) + dedupe.duplicate_count,
        "fetched_attempts": (state.get("fetched_attempts") or 0) + 1,
        "api_unavailable": api_unavailable,
        "errors": errors,
        "run_notes": notes,
    }


def check_posting_count(state: ScoutState) -> dict:
    """Count relevant unique postings and note whether the target is met."""
    postings = state.get("unique_postings") or []
    relevant, excluded, _notes = filter_relevant_postings(
        postings,
        role=state.get("role", ""),
        seniority=state.get("seniority"),
        work_mode=state.get("work_mode"),
    )
    target = state.get("target_posting_count") or get_settings().target_postings
    count = len(relevant)
    sufficient = count >= target
    if sufficient:
        note = f"Posting check: {count} relevant unique postings meet the target of {target}."
    else:
        note = (
            f"Posting check: only {count} relevant unique posting(s) against a "
            f"target of {target}; broadening may be needed."
        )
    if excluded:
        note += f" {excluded} posting(s) did not pass relevance filters."
    return {
        "relevant_unique_count": count,
        "posting_count_sufficient": sufficient,
        "run_notes": [note],
    }


def broaden_search(state: ScoutState) -> dict:
    """Broaden titles/location. Routing enforces the two-retry maximum."""
    retry = state.get("retry_count") or 0
    if retry >= MAX_BROADEN_RETRIES:
        return {
            "run_notes": ["Broadening limit reached; continuing with available postings."],
        }

    plan_value = state.get("search_plan")
    if not plan_value:
        return {
            "errors": ["Cannot broaden search without a search plan."],
            "run_notes": ["Broadening skipped: missing search plan."],
        }
    plan = (
        plan_value
        if isinstance(plan_value, SearchPlan)
        else SearchPlan.model_validate(plan_value)
    )
    if not plan.country:
        return {
            "api_unavailable": True,
            "errors": ["Cannot broaden search without a supported country."],
            "run_notes": ["Broadening skipped: missing country."],
        }

    new_retry = retry + 1
    role = state.get("role", "")
    variants = _title_variants(role, broad=True)
    days = state.get("date_range")
    if new_retry == 1:
        chosen = variants[1:5] or variants
        location = state.get("location", "")
        max_days = days
    else:
        # Second retry: widen to the whole country and a longer window.
        chosen = variants[:8]
        location = ""
        max_days = (days + 30) if days else 90

    queries: list[SearchQuery] = []
    for variant in chosen:
        query = variant + (" remote" if state.get("work_mode") == "remote" else "")
        queries.append(
            _query_for(
                query=query,
                location=location,
                country=plan.country,
                pages=get_settings().jobs_max_pages,
                max_days_old=max_days,
            )
        )

    new_plan = SearchPlan(
        role=role,
        location=plan.location,
        country=plan.country,
        queries=queries[:5],
        target_postings=plan.target_postings,
        rationale=(
            f"Broadening retry {new_retry}: alternative titles"
            + (" and a country-wide location." if new_retry == 2 else ".")
        ),
        created_by="deterministic_fallback",
    )
    return {
        "retry_count": new_retry,
        "search_plan": new_plan,
        "run_notes": [
            f"Broadening retry {new_retry} of {MAX_BROADEN_RETRIES}: "
            f"{len(new_plan.queries)} query/queries; "
            f"location={'country-wide' if new_retry == 2 else location}."
        ],
    }


def analyze_market_node(state: ScoutState) -> dict:
    """Run deterministic analysis, with optional LLM skill discovery."""
    currency = state.get("currency") or infer_currency(state.get("location"))
    llm = _llm(max_tokens=1200)
    postings = state.get("unique_postings") or []
    try:
        analysis = run_market_analysis(
            postings,
            role=state.get("role", ""),
            location=state.get("location", ""),
            target_currency=currency,
            total_fetched=len(state.get("raw_postings") or []),
            duplicates_removed=state.get("duplicate_count") or 0,
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            llm=llm,
        )
    except Exception as exc:
        message = f"Market analysis failed: {type(exc).__name__}: {exc}"
        analysis = run_market_analysis(
            [],
            role=state.get("role", ""),
            location=state.get("location", ""),
            target_currency=currency,
            total_fetched=len(state.get("raw_postings") or []),
            duplicates_removed=state.get("duplicate_count") or 0,
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            llm=None,
        )
        return {
            "analysis_results": analysis,
            "errors": [message],
            "run_notes": ["Analysis failed; an empty, clearly limited analysis was produced."],
        }

    return {
        "analysis_results": analysis,
        "run_notes": [
            f"Market analysis complete: {analysis.analyzed_postings} relevant "
            f"posting(s), {analysis.compensation.sample_size} salary observation(s), "
            f"{len(analysis.skills)} skills."
        ],
    }


def generate_brief_node(state: ScoutState) -> dict:
    """Create the final validated MarketBrief."""
    analysis = state.get("analysis_results")
    if analysis is None:
        analysis = run_market_analysis(
            [],
            role=state.get("role", ""),
            location=state.get("location", ""),
            target_currency=state.get("currency") or infer_currency(state.get("location")),
            total_fetched=len(state.get("raw_postings") or []),
            duplicates_removed=state.get("duplicate_count") or 0,
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            llm=None,
        )

    common = dict(
        postings=state.get("unique_postings") or [],
        target_postings=state.get("target_posting_count") or 30,
        retry_count=state.get("retry_count") or 0,
        api_unavailable=bool(state.get("api_unavailable")),
        errors=list(state.get("errors") or []),
        run_notes=list(state.get("run_notes") or []),
    )
    llm = _llm(temperature=0.2, max_tokens=2200)
    error_note: list[str] = []
    try:
        brief = generate_market_brief(analysis, llm=llm, **common)
    except Exception as exc:
        error_note.append(
            f"LLM brief generation failed ({type(exc).__name__}); deterministic "
            "fallback used."
        )
        brief = generate_market_brief(analysis, llm=None, **common)

    return {
        "market_brief": brief,
        "errors": error_note if error_note else [],
        "run_notes": [
            f"Market brief generated via {brief.generation_method.replace('_', ' ')}."
        ],
    }
