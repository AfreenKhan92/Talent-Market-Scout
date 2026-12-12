# Sample run — Clear request (SIMULATED)

> **SIMULATED FIXTURE — Adzuna credentials were unavailable when this sample was generated. The job postings below are synthetic and must not be presented as real market evidence. The LangGraph workflow, analysis calculations and report format are real.**

## Input

```json
{
  "role": "Data Analyst",
  "location": "Bangalore, India",
  "seniority": null,
  "work_mode": null,
  "currency": "INR",
  "date_range": 30
}
```

## Clarification

No clarification was required; the graph proceeded directly.

## Run log

- Request received: role='Data Analyst', location='Bangalore, India', seniority='any', work_mode='any'.
- Clarity check: request is specific enough; no clarification required.
- LLM is not configured. Deterministic search plan used.
- Fetched 48 posting(s) from 4 successful API call(s); 36 duplicate(s) removed cumulatively.
- Posting check: 12 relevant unique postings meet the target of 10.
- Market analysis complete: 12 relevant posting(s), 10 salary observation(s), 17 skills.
- Market brief generated via deterministic fallback.

## Report

# Talent Market Brief: Data Analyst in Bangalore, India

*Generated 2026-12-12T20:09:21.394276+00:00 · deterministic fallback*

## Summary

12 unique relevant postings from 12 employers were found for Data Analyst in Bangalore, India. The most requested skill is SQL (12 of 12 postings). The median disclosed annual salary is ₹1,325,000 (83% of postings disclosed usable salary).

## Key metrics

| Metric | Value |
|---|---|
| Relevant unique postings | 12 |
| Unique employers | 12 |
| Salary median (annual) | ₹1,325,000 |
| Middle 50% salary range | ₹1,162,500 – ₹1,525,000 |
| Salary disclosure | 83% (10/12) |
| Postings in last 14 days | 12 |
| Postings in last 30 days | 12 |
| Median posting age | 7.9 days |
| Hiring outlook | Favourable |

**Outlook:** A healthy volume of postings from multiple employers suggests a workable hiring market.

### Salary exclusions

2 missing, 0 predicted, 0 unsupported currency, 0 unparseable.

## Most requested skills

| Skill | Postings | Share |
|---|---:|---:|
| SQL | 12 | 100% |
| Data Visualization | 7 | 58% |
| Python | 7 | 58% |
| Communication | 6 | 50% |
| Excel | 6 | 50% |
| Tableau | 6 | 50% |
| Power BI | 5 | 42% |
| A/B Testing | 2 | 17% |
| Statistics | 2 | 17% |
| Attention to Detail | 1 | 8% |

## Evidence-backed insights

### SQL is requested in 12 postings.

- **Confidence:** Medium
- **Supporting postings:** 12
- 100% of the analysed postings mention SQL; supporting posting ids are included in the report.

### Data Visualization is requested in 7 postings.

- **Confidence:** Medium
- **Supporting postings:** 7
- 58% of the analysed postings mention Data Visualization; supporting posting ids are included in the report.

### Python is requested in 7 postings.

- **Confidence:** Medium
- **Supporting postings:** 7
- 58% of the analysed postings mention Python; supporting posting ids are included in the report.

### Median disclosed annual salary is ₹1,325,000.

- **Confidence:** Medium
- **Supporting postings:** 10
- Calculated from 10 usable salary observation(s), 83% of postings.

### 12 unique employers posted 12 relevant roles.

- **Confidence:** Medium
- **Supporting postings:** 12
- Employer breadth is based on normalized employer names in the analysed postings.

## Recommendations

### Publish a transparent salary band and prioritise the most requested skills.

- **Suggested job title:** Data Analyst
- **Suggested salary band:** ₹1,162,500 – ₹1,525,000 per year (median ₹1,325,000)
- **Skills to prioritise:** SQL, Data Visualization, Python, Communication, Excel
- **Why:** Salary transparency and the skills most frequently requested by employers improve relevance and response quality.

### Screen and interview for the highest-signal skills first.

- **Suggested job title:** Data Analyst
- **Suggested salary band:** ₹1,162,500 – ₹1,525,000 per year (median ₹1,325,000)
- **Skills to prioritise:** SQL, Data Visualization, Python
- **Why:** These skills appear most often in the 12 analysed postings and are the clearest market signal.

## Data limitations

- Adzuna salary fields are treated as annual amounts; salaries parsed from descriptions are annualized with standard full-time assumptions.
- Data source is a single jobs API (Adzuna); it may not cover every live vacancy, and duplicate or reposted adverts can affect counts.
- No LLM was configured, so narrative text and recommendations were generated deterministically from calculated metrics.

## Methodology notes

- Request received: role='Data Analyst', location='Bangalore, India', seniority='any', work_mode='any'.
- Clarity check: request is specific enough; no clarification required.
- LLM is not configured. Deterministic search plan used.
- Fetched 48 posting(s) from 4 successful API call(s); 36 duplicate(s) removed cumulatively.
- Posting check: 12 relevant unique postings meet the target of 10.
- Market analysis complete: 12 relevant posting(s), 10 salary observation(s), 17 skills.
- Skills were counted once per posting using 17 canonical labels; posting ids are retained as evidence.
- LLM skill discovery was not used; skills come from the deterministic taxonomy.
- Brief generated deterministically because no LLM is configured.
- All demand, compensation and skill counts are calculated in Python; LLM insights are interpretations of those numbers.
- Confidence thresholds — High   = at least 20 analysed postings, at least 10 supporting postings, and          evidence in at least 30% of the sample. Medium = at least 10 analysed postings and at least 5 supporting postings. Low    = anything smaller or incomplete.

## Source postings

- [Data Analyst — Northstar Retail (Bangalore, India)](https://example.com/sample-jobs/1)
- [Data Analyst — Orbit Fintech (Bangalore, India)](https://example.com/sample-jobs/2)
- [Business Data Analyst — Lumen Health (Bangalore, India)](https://example.com/sample-jobs/3)
- [Data Analyst — Vertex Mobility (Bangalore, India)](https://example.com/sample-jobs/4)
- [Analytics Analyst — Saffron Commerce (Bangalore, India)](https://example.com/sample-jobs/5)
- [Data Analyst — Bluewave Media (Bangalore, India)](https://example.com/sample-jobs/6)
- [Data Analyst — Kite Logistics (Bangalore, India)](https://example.com/sample-jobs/7)
- [Business Intelligence Analyst — Aster Energy (Bangalore, India)](https://example.com/sample-jobs/8)
- [Data Analyst — Cedar Education (Bangalore, India)](https://example.com/sample-jobs/9)
- [Data Analyst — Mint Payments (Bangalore, India)](https://example.com/sample-jobs/10)
- [Data Analyst — Harbour Travel (Bangalore, India)](https://example.com/sample-jobs/11)
- [Data Analyst — Pine Labs (Bangalore, India)](https://example.com/sample-jobs/12)

---

*Salary figures are annualized. Missing salaries are not imputed. Confidence tags: High = ≥20 analysed postings, ≥10 supporting, ≥30% share; Medium = ≥10 analysed and ≥5 supporting; Low = smaller/incomplete sample. See the JSON report for full posting ids and traceability.*

