# Talent Market Scout

An AI-powered talent-market research agent for recruiters and hiring managers.
Enter a role and location; the agent checks whether the request is clear, plans a
live job search, fetches real postings from the Adzuna Jobs API, removes
duplicates, analyzes demand/salary/skills, and produces an evidence-backed report
that can be downloaded as JSON or Markdown.

Built for the Joveo AI Enablement Intern technical assessment with **Python 3.11+,
LangGraph, LangChain, Pydantic, Adzuna and Streamlit**.

---

## 1. What it does

1. **Understands the hiring request** — role, location, and optional seniority,
   work mode, currency and date range.
2. **Checks clarity** — vague titles ("Engineer") and broad locations ("Texas")
   trigger 1–3 targeted questions.
3. **Pauses for human input** using `interrupt()` and resumes the **same**
   LangGraph execution with `Command(resume=...)`; the graph is never restarted.
4. **Creates a search plan** — an LLM bound to the `search_jobs` tool proposes
   alternative job titles; deterministic fallback queries are used without an LLM.
5. **Fetches live postings** through the official Adzuna API, with paging, date
   filters, timeouts and retry/rate-limit handling.
6. **Removes duplicates** deterministically by posting id, canonical URL, and
   normalized title + employer + location.
7. **Broadens the search** when the relevant sample is below target, up to two
   retries, then continues honestly with the available data.
8. **Analyzes demand, compensation and skills** in Python. Missing salary is never
   imputed; counts are traceable to posting ids.
9. **Generates a validated `MarketBrief`** with Pydantic. The LLM writes narrative
   and recommendations, but cannot change calculated metrics or invent counts.
10. **Displays and downloads** a Streamlit dashboard with JSON and Markdown reports.

---

## 2. Project structure

```
talent-market-scout/
├── app.py                      # Streamlit UI (thin; calls the graph)
├── requirements.txt
├── .env.example
├── .gitignore
├── pytest.ini
├── README.md
│
├── agent/
│   ├── __init__.py
│   ├── graph.py                # StateGraph, MemorySaver, conditional edges
│   ├── state.py                # TypedDict ScoutState + initial state
│   ├── nodes.py                # 9 graph nodes
│   ├── routing.py              # conditional-edge functions
│   ├── prompts.py              # LLM prompt templates
│   └── schemas.py              # Pydantic API/analysis/report models
│
├── tools/
│   ├── __init__.py
│   └── jobs_api.py             # Adzuna client + @tool search_jobs
│
├── services/
│   ├── __init__.py
│   ├── analysis.py             # demand, skills, confidence, outlook
│   ├── salary.py               # parsing, period/FX normalization, percentiles
│   ├── skill_normalizer.py     # taxonomy, aliases, batching, evidence merge
│   ├── deduplication.py        # deterministic duplicate removal
│   └── briefing.py             # MarketBrief assembly + JSON/Markdown downloads
│
├── utils/
│   ├── __init__.py
│   └── config.py               # env settings, country/currency, LLM factory
│
├── samples/
│   ├── generate_samples.py
│   ├── clear_request.json / .md
│   ├── clear_report.json / .md
│   ├── ambiguous_request.json / .md
│   └── ambiguous_report.json / .md
│
└── tests/
    ├── conftest.py
    ├── test_graph.py
    ├── test_salary.py
    ├── test_deduplication.py
    ├── test_analysis.py
    └── test_jobs_api.py
```

---

## 3. Architecture

```mermaid
flowchart TD
    UI[Streamlit UI] -->|invoke / Command resume| G[LangGraph StateGraph]
    G --> MS[(MemorySaver checkpoint)]
    G -->|LLM tool calls| T[search_jobs @tool]
    T --> A[Adzuna Jobs API]
    G --> S[analysis / salary / skill services]
    S --> P[Pydantic MarketBrief]
    P --> UI
```

The UI only starts/resumes the graph and renders the final `MarketBrief`. All
agent decisions live in `agent/`; external API access lives in `tools/`; all
calculations live in `services/`.

### LangGraph workflow

```mermaid
flowchart TD
    START --> intake_request
    intake_request --> check_clarity
    check_clarity -->|needs clarification| clarify_request
    clarify_request -->|interrupt / resume| check_clarity
    check_clarity -->|clear| create_search_plan
    create_search_plan --> fetch_job_postings
    fetch_job_postings --> check_posting_count
    check_posting_count -->|enough relevant| analyze_market
    check_posting_count -->|below target, retry < 2| broaden_search
    broaden_search --> fetch_job_postings
    analyze_market --> generate_market_brief
    generate_market_brief --> END
```

The graph is a real `StateGraph` (`agent/graph.py`) with `START`, `END`,
conditional edges, `interrupt()`, `Command(resume=...)` and a `MemorySaver`
checkpointer. Routing is done by `agent/routing.py`, not by the UI.

### Node responsibilities

| Node | Responsibility |
|---|---|
| `intake_request` | Normalize input, set run defaults and target sample size |
| `check_clarity` | Deterministic clarity rules (+ optional LLM review) → `needs_clarification` |
| `clarify_request` | Call `interrupt(payload)`; on resume merge answers into typed state |
| `create_search_plan` | Bind `search_jobs` to the LLM, read tool calls, validate a `SearchPlan` |
| `fetch_job_postings` | Execute the plan via the tool, collect errors, deduplicate |
| `check_posting_count` | Count **relevant** unique postings vs. target |
| `broaden_search` | Add alternative titles / widen location; max 2 retries |
| `analyze_market` | Deterministic demand, salary and skill analysis |
| `generate_market_brief` | LLM interpretation → validated `MarketBrief` (with fallback) |

---

## 4. Typed graph state

`agent/state.py` defines `ScoutState` as a `TypedDict`. List fields that
accumulate across retries use LangGraph reducers (`operator.add`).

| Field | Type | Purpose |
|---|---|---|
| `role`, `location` | `str` | User request |
| `seniority`, `work_mode`, `currency` | `str \| None` | Optional preferences |
| `date_range` | `int \| None` | Days back for the Adzuna date filter |
| `clarification_questions` | `list[ClarificationQuestion]` | Questions shown in the UI |
| `clarification_answers` | `dict[str, str]` | Answers merged after resume |
| `clarification_rounds` | `int` | Prevents endless clarification (max 2) |
| `needs_clarification` | `bool` | Routing signal written by `check_clarity` |
| `clarity_reasons` | `list[str]` | Audit trail for the clarity decision |
| `search_plan` | `SearchPlan \| None` | Validated queries, country, target |
| `raw_postings` | `Annotated[list[dict], add]` | Every API result (append-only audit) |
| `unique_postings` | `list[dict]` | Deduplicated postings |
| `retry_count` | `int` | Broadening attempts (max 2) |
| `target_posting_count` | `int` | Desired relevant sample |
| `duplicate_count` | `int` | Cumulative duplicates removed |
| `fetched_attempts` | `int` | Number of fetch-node runs |
| `api_unavailable` | `bool` | True when all API calls failed |
| `relevant_unique_count` | `int` | Count after relevance filters |
| `posting_count_sufficient` | `bool` | Whether target was met |
| `analysis_results` | `MarketAnalysis \| None` | Deterministic metrics |
| `market_brief` | `MarketBrief \| None` | Final validated report |
| `errors` | `Annotated[list[str], add]` | User-visible API/runtime errors |
| `run_notes` | `Annotated[list[str], add]` | Methodology / audit log |

Each node returns only the fields it owns. For example, `fetch_job_postings`
updates postings/fetch state, while `analyze_market` updates `analysis_results`.

---

## 5. Human-in-the-loop (real interrupt, not a form restart)

The Streamlit app creates a stable `thread_id` for each report run and stores the
graph + `MemorySaver` in `st.cache_resource`. On an ambiguous request:

```python
# agent/nodes.py — clarify_request
payload = {"type": "clarification_required", "questions": [...]}
answers = interrupt(payload)          # pauses; checkpoint is written
updates = _apply_answers(state, answers)
```

The UI sees the interrupt payload, renders text inputs, and on **Continue** calls:

```python
graph.invoke(Command(resume=answers), config)
```

The same `thread_id` is reused, so LangGraph resumes from the checkpoint at
`clarify_request`. The graph does **not** start from `intake_request` again. The
resumed node re-executes, `interrupt()` returns the answers, and the graph
re-checks clarity. If answers are still incomplete, it asks once more (maximum two
rounds), then proceeds with a disclosed limitation.

`MemorySaver` is in-memory by design for this assessment; checkpoints disappear
when the process restarts (no database required).

---

## 6. Jobs API integration

`tools/jobs_api.py` contains a small `AdzunaClient` and a LangChain tool:

```python
@tool
def search_jobs(query, location, country, page=1,
                results_per_page=50, max_days_old=30) -> dict:
    """Search live job postings through the official Adzuna jobs API."""
```

* Endpoint: `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`
* Supports keywords (`what`), location (`where`), paging, page size (max 50) and
  `max_days_old` date filtering.
* Normalizes employer, title, description, location, salary, posting date and
  source URL into the `JobPosting` Pydantic model.
* Excludes Adzuna **predicted** salaries from market metrics.
* Uses a timeout, a `requests` retry adapter, and explicit errors for
  `api_timeout`, `connection_error`, `rate_limited`, `authentication_error`,
  `unsupported_country`, `server_error` and `missing_credentials`.
* If all calls fail, the graph does **not** invent postings. It records the error,
  skips pointless broadening, and produces a report that states no market
  statistics could be calculated.

**Tool binding:** `create_search_plan` calls `llm.bind_tools([search_jobs])`.
The model chooses 1–4 queries (and is prompted with the location/country). The
graph validates those tool-call arguments into `SearchQuery` objects and later
executes the same tool in `fetch_job_postings`. Without an LLM, a deterministic
plan using equivalent titles is used.

Adzuna requires a free developer account: <https://developer.adzuna.com/>.
Supported country codes are limited to Adzuna's markets (`in`, `us`, `gb`, `ca`,
`au`, `de`, `fr`, `es`, `it`, `nl`, `be`, `at`, `ch`, `br`, `mx`, `nz`, `pl`,
`sg`, `za`). The app asks for a more specific location if the country cannot be
determined.

---

## 7. Duplicate removal and broadening

`services/deduplication.py` compares:

1. Adzuna posting id;
2. canonical URL (lowercase host/path, tracking query removed, fragment removed);
3. normalized title + normalized employer + normalized primary location.

Employer normalization removes legal suffixes (`Pvt Ltd`, `LLC`, `Inc`, etc.).
Title normalization removes noise such as "urgent" and work-mode decorations.
The first occurrence is kept and a short removal audit list is produced.

If **relevant unique** postings are below the target:

* retry 1: alternative equivalent job titles (e.g. Developer ↔ Engineer, Data
  Analyst → Business Data Analyst) with the same location;
* retry 2: more titles, a country-wide Adzuna search, and a longer date window;
* after two retries the graph stops, analyzes what it has, and discloses that the
  sample is below target. It never silently presents a small sample as complete.

---

## 8. Market metrics

### Demand and volume

* Relevant unique postings after filtering by role tokens, work mode (text-based,
  because Adzuna has no structured work-arrangement field) and clear seniority
  mismatches.
* Unique employers based on normalized employer names.
* Postings in the last 14/30 days and median posting age.
* Most active employers.

### Compensation

* Adzuna salary fields are treated as **annual** amounts in the country currency.
* Hourly → ×2080, daily → ×260, monthly → ×12 before comparison.
* Salaries in descriptions are parsed only when the API has no salary; the parser
  is conservative and requires a currency plus a period or Indian LPA notation.
* One midpoint per posting (from min/max) is used, not both ends.
* Predicted salaries, missing salaries, unknown currencies and implausible values
  are excluded with counts.
* Currency conversion uses a small **static planning FX table** (not live FX) and
  is disclosed as a limitation.
* Median, P25 and P75 use linear interpolation (same method as NumPy's default).
* Disclosure rate = usable salary observations / relevant postings.
* Missing salary is **never** imputed.

### Skills

* A readable alias taxonomy in `services/skill_normalizer.py` merges spelling
  variants (`JS` → JavaScript, `postgres` → PostgreSQL, `team player` →
  Collaboration, etc.).
* Deterministic regex matching runs for every posting.
* An optional LLM extracts extra explicitly-mentioned skills. Postings are sent in
  batches of 20, so 201+ postings require 11+ calls rather than one enormous
  prompt.
* A skill counts at most once per posting; every skill retains supporting posting
  ids.
* If an LLM batch fails, deterministic skills are retained and the failure is
  disclosed.

### Confidence

Confidence is assigned deterministically after LLM output, never trusted blindly:

| Confidence | Threshold |
|---|---|
| **High** | ≥20 analysed postings, ≥10 supporting postings, and ≥30% share |
| **Medium** | ≥10 analysed postings and ≥5 supporting postings |
| **Low** | Smaller or incomplete evidence |

LLM insight support counts are clamped to the number of analysed postings, and
the confidence tag is recalculated in Python.

### Hiring outlook

The required enum is derived from observed market activity:

* **Competitive** — ≥30 relevant postings and ≥15 employers.
* **Favourable** — ≥10 postings and ≥5 employers.
* **Hard to fill** — thinner market, or fewer than 5 postings (explanation states
  that the outlook is not assessable).

It is an indicator from posting data, not a forecast.

---

## 9. Structured output

The final `MarketBrief` is a Pydantic model containing:

* role, location, summary;
* demand and compensation summaries;
* top skills with posting counts, share and posting ids;
* insights with finding, confidence, supporting count and explanation;
* recommendations with suggested title, salary band, skills to prioritise and
  rationale;
* `hiring_outlook` restricted to `Favourable | Competitive | Hard to fill` plus a
  one-line explanation;
* run notes, data limitations and source posting references.

LLM narrative is requested via `with_structured_output(LLMInterpretation)`, with
one retry. If the provider fails or returns invalid data, the brief is built by a
deterministic fallback and labelled `deterministic_fallback`. Statistics in the
brief always come from `MarketAnalysis`; calculated metrics and LLM
interpretation are clearly separated.

---

## 10. Error handling

| Situation | Behaviour |
|---|---|
| Vague title / broad location | Graph interrupts and asks 1–3 questions |
| Incomplete answers | Re-checks; up to 2 rounds, then proceeds with a limitation |
| No relevant postings | Report states no market statistics; no fabricated data |
| Very few postings | Low confidence + explicit small-sample limitation |
| Missing salary | Excluded; no imputation; disclosure rate shown |
| Mixed periods/currencies | Annualized + converted; exclusions disclosed |
| Duplicate postings | Deterministic removal with audit reason |
| >200 postings | Skill extraction batched (20 per LLM call) |
| API timeout | Clear error; graph continues without invented data |
| Rate limit / auth | Explicit error code/message; broadening skipped when API is down |
| Invalid LLM output | One retry, then deterministic fallback |
| LLM provider failure | Deterministic plan/skills/brief with disclosure |
| Unknown/unsupported country | Clarification asks for city/country; fetch fails clearly |

No fake job data is used by the application. The only fixtures are in `tests/` and
the clearly labelled sample runs.

---

## 11. Installation

### Windows PowerShell

```powershell
cd talent-market-scout
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
cd talent-market-scout
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your Adzuna credentials and (optionally) an LLM key.

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Yes for live data | Free Adzuna developer credentials |
| `LLM_PROVIDER` | Optional | `openai`, `openai_compatible`, `openrouter`, `groq`, `google`, `anthropic`, `ollama` |
| `LLM_MODEL` | Optional | Model name, e.g. `gemini-2.0-flash`, `gpt-4o-mini` |
| `LLM_API_KEY` | Optional | Provider API key |
| `LLM_BASE_URL` | Optional | Override for OpenAI-compatible endpoints |
| `JOBS_TIMEOUT_SECONDS` | No | Default `20` |
| `JOBS_RESULTS_PER_PAGE` | No | Default `50` (Adzuna max) |
| `JOBS_MAX_PAGES` | No | Default `2` pages for the primary query |
| `TARGET_POSTINGS` | No | Default target `30` |
| `MIN_POSTINGS` | No | Default minimum sample marker `10` |

Never commit `.env`; it is in `.gitignore`.

> The app works without an LLM using deterministic planning, skill extraction and
> report text. It **cannot** fetch real postings without Adzuna credentials, and
> will show a clear limitation instead of fabricating results.

---

## 12. Run the application

```powershell
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>). Enter a role and
location in the sidebar and click **Generate Market Report**. If the request is
ambiguous, answer the questions and click **Continue report**.

### Tests

```powershell
pytest -q
```

The suite mocks the Adzuna API and LLM; it never calls external services. It covers
salary normalization, percentiles, duplicate removal, skill aliases, confidence,
routing, a real interrupt/resume on the same thread, two-retry broadening, empty
API responses, API errors, and batching of 201+ postings.

### Regenerate sample runs

```powershell
python samples/generate_samples.py
```

---

## 13. Samples

`clear_request.*` and `ambiguous_request.*` document two runs. Because this build
environment had no Adzuna credentials, the postings in the samples are a
**clearly labelled simulated fixture**; they are not real market evidence. The
graph, pause/resume, calculations and report format are the real implementation.

* **Clear request** — Data Analyst, Bangalore: no clarification, deterministic plan,
  12 relevant simulated postings.
* **Ambiguous request** — Engineer, Texas: the graph interrupts with two questions
  ("What specific Engineer discipline…?" and "Which city or metro area…?"), then
  resumes the same thread with Backend Engineer / Austin, Texas.

Each sample includes the input, questions/answers, final JSON and final Markdown.

---

## 14. Known limitations

* **Adzuna only.** One jobs source; coverage varies by country, and some adverts are
  reposts. Counts are not a census of the labour market.
* **MemorySaver is in-memory.** Checkpoints are lost on process restart; this is
  intentional for the assessment (no database).
* **Work mode is text-inferred.** Adzuna has no structured remote/hybrid/on-site
  filter, so postings that do not state a mode are excluded when a mode is
  requested.
* **Salary conversion uses static FX rates.** Converted salaries are approximate.
  Adzuna salary fields are assumed annual; salaries parsed from descriptions use
  standard full-time assumptions (2080 hours, 260 days).
* **Disclosure bias.** Employers that disclose salary may differ from those that do
  not; compensation results are not representative when disclosure is low.
* **LLM variability.** Narrative wording can vary; metrics and confidence are
  recalculated in Python. Without an LLM key, narrative is deterministic.
* **No authentication, database, Docker, Redis or queues** by design.
* **No scraping.** Only the official Adzuna API is used.

---

## 15. Interview explanation (short version)

> "I built a LangGraph agent with a typed state and nine nodes. The graph checks
> whether the request is clear; if not, it calls `interrupt()` and pauses at a
> MemorySaver checkpoint. Streamlit collects the answers and resumes the same
> thread with `Command(resume=...)`. The planner binds the Adzuna `search_jobs`
> tool to the LLM so the model proposes search queries; the graph validates and
> executes them through the tool. Postings are deduplicated deterministically. If
> the relevant sample is below target, the graph broadens alternative titles up to
> two times. Analysis is pure Python: salary annualization, currency conversion,
> median/P25/P75, disclosure rate, employer breadth and skill counts with posting
> ids. The LLM writes the narrative and recommendations using structured output,
> but Pydantic and Python guards keep the statistics and confidence tags honest.
> If the API or LLM fails, the app reports the limitation rather than inventing
> data."

### Key design choices to defend

* **Why LangGraph?** The workflow has a genuine pause/resume plus conditional
  retries; a simple chain or UI form cannot preserve the same checkpointed
  execution.
* **Why deterministic analysis?** Recruiters need reproducible numbers and
  traceability; the LLM is used for interpretation and language, not arithmetic.
* **Why confidence thresholds?** Small samples should not produce false certainty.
  Thresholds are explicit, tested, and applied after LLM output.
* **Why batching?** 200+ postings in one prompt is expensive and unreliable;
  batches of 20 keep prompts manageable and allow per-batch fallback.
* **Why static FX?** A live FX dependency would add failure modes and is not needed
  for a comparative market estimate; the approximation is disclosed.
