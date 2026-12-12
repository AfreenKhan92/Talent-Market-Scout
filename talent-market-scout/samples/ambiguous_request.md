# Sample run — Ambiguous request (SIMULATED)

> **SIMULATED FIXTURE — Adzuna credentials were unavailable when this sample was generated. The job postings below are synthetic and must not be presented as real market evidence. The LangGraph workflow, analysis calculations and report format are real.**

## Input

```json
{
  "role": "Engineer",
  "location": "Texas",
  "seniority": null,
  "work_mode": null,
  "currency": null,
  "date_range": 30
}
```

## Clarification

The graph paused with these questions:
- What specific Engineer discipline are you hiring for? For example: Backend Engineer, Data Engineer, Mechanical Engineer.
- Which city or metro area should I search near Texas? For example: Austin, Dallas, Houston.

Answers supplied via `Command(resume=...)` on the same thread:

```json
{
  "role": "Backend Engineer",
  "location": "Austin, Texas"
}
```

## Run log

- Request received: role='Engineer', location='Texas', seniority='any', work_mode='any'.
- Clarity check: clarification required.
- Clarification round 1 resumed with 2 answer(s) for field(s): location, role.
- Clarity check: request is specific enough; no clarification required.
- LLM is not configured. Deterministic search plan used.
- Fetched 30 posting(s) from 3 successful API call(s); 20 duplicate(s) removed cumulatively.
- Posting check: 10 relevant unique postings meet the target of 10.
- Market analysis complete: 10 relevant posting(s), 10 salary observation(s), 6 skills.
- Market brief generated via deterministic fallback.

## Report

# Talent Market Brief: Backend Engineer in Austin, Texas

*Generated 2026-12-12T20:09:21.456579+00:00 · deterministic fallback*

## Summary

10 unique relevant postings from 10 employers were found for Backend Engineer in Austin, Texas. The most requested skill is AWS (10 of 10 postings). The median disclosed annual salary is $150,000 (100% of postings disclosed usable salary).

## Key metrics

| Metric | Value |
|---|---|
| Relevant unique postings | 10 |
| Unique employers | 10 |
| Salary median (annual) | $150,000 |
| Middle 50% salary range | $141,000 – $163,750 |
| Salary disclosure | 100% (10/10) |
| Postings in last 14 days | 9 |
| Postings in last 30 days | 9 |
| Median posting age | 7.5 days |
| Hiring outlook | Favourable |

**Outlook:** A healthy volume of postings from multiple employers suggests a workable hiring market.

### Salary exclusions

0 missing, 0 predicted, 0 unsupported currency, 0 unparseable.

## Most requested skills

| Skill | Postings | Share |
|---|---:|---:|
| AWS | 10 | 100% |
| Docker | 10 | 100% |
| Kubernetes | 10 | 100% |
| PostgreSQL | 10 | 100% |
| Python | 10 | 100% |
| REST APIs | 10 | 100% |

## Evidence-backed insights

### AWS is requested in 10 postings.

- **Confidence:** Medium
- **Supporting postings:** 10
- 100% of the analysed postings mention AWS; supporting posting ids are included in the report.

### Docker is requested in 10 postings.

- **Confidence:** Medium
- **Supporting postings:** 10
- 100% of the analysed postings mention Docker; supporting posting ids are included in the report.

### Kubernetes is requested in 10 postings.

- **Confidence:** Medium
- **Supporting postings:** 10
- 100% of the analysed postings mention Kubernetes; supporting posting ids are included in the report.

### Median disclosed annual salary is $150,000.

- **Confidence:** Medium
- **Supporting postings:** 10
- Calculated from 10 usable salary observation(s), 100% of postings.

### 10 unique employers posted 10 relevant roles.

- **Confidence:** Medium
- **Supporting postings:** 10
- Employer breadth is based on normalized employer names in the analysed postings.

## Recommendations

### Publish a transparent salary band and prioritise the most requested skills.

- **Suggested job title:** Backend Engineer
- **Suggested salary band:** $141,000 – $163,750 per year (median $150,000)
- **Skills to prioritise:** AWS, Docker, Kubernetes, PostgreSQL, Python
- **Why:** Salary transparency and the skills most frequently requested by employers improve relevance and response quality.

### Screen and interview for the highest-signal skills first.

- **Suggested job title:** Backend Engineer
- **Suggested salary band:** $141,000 – $163,750 per year (median $150,000)
- **Skills to prioritise:** AWS, Docker, Kubernetes
- **Why:** These skills appear most often in the 10 analysed postings and are the clearest market signal.

## Data limitations

- Adzuna salary fields are treated as annual amounts; salaries parsed from descriptions are annualized with standard full-time assumptions.
- Data source is a single jobs API (Adzuna); it may not cover every live vacancy, and duplicate or reposted adverts can affect counts.
- No LLM was configured, so narrative text and recommendations were generated deterministically from calculated metrics.

## Methodology notes

- Request received: role='Engineer', location='Texas', seniority='any', work_mode='any'.
- Clarity check: clarification required.
- Clarification round 1 resumed with 2 answer(s) for field(s): location, role.
- Clarity check: request is specific enough; no clarification required.
- LLM is not configured. Deterministic search plan used.
- Fetched 30 posting(s) from 3 successful API call(s); 20 duplicate(s) removed cumulatively.
- Posting check: 10 relevant unique postings meet the target of 10.
- Market analysis complete: 10 relevant posting(s), 10 salary observation(s), 6 skills.
- Skills were counted once per posting using 6 canonical labels; posting ids are retained as evidence.
- LLM skill discovery was not used; skills come from the deterministic taxonomy.
- Brief generated deterministically because no LLM is configured.
- All demand, compensation and skill counts are calculated in Python; LLM insights are interpretations of those numbers.
- Confidence thresholds — High   = at least 20 analysed postings, at least 10 supporting postings, and          evidence in at least 30% of the sample. Medium = at least 10 analysed postings and at least 5 supporting postings. Low    = anything smaller or incomplete.

## Source postings

- [Backend Engineer — Longhorn Systems (Austin, Texas)](https://example.com/sample-jobs/1)
- [Backend Engineer — Bluebonnet Cloud (Austin, Texas)](https://example.com/sample-jobs/2)
- [Backend Engineer — Austin Data Works (Austin, Texas)](https://example.com/sample-jobs/3)
- [Backend Engineer — Hill Country Tech (Austin, Texas)](https://example.com/sample-jobs/4)
- [Backend Engineer — Capitol Platforms (Austin, Texas)](https://example.com/sample-jobs/5)
- [Backend Engineer — River City Software (Austin, Texas)](https://example.com/sample-jobs/6)
- [Backend Engineer — Lone Star Fintech (Austin, Texas)](https://example.com/sample-jobs/7)
- [Backend Engineer — Colorado River Labs (Austin, Texas)](https://example.com/sample-jobs/8)
- [Backend Engineer — Bat City AI (Austin, Texas)](https://example.com/sample-jobs/9)
- [Backend Engineer — Congress Avenue Labs (Austin, Texas)](https://example.com/sample-jobs/10)

---

*Salary figures are annualized. Missing salaries are not imputed. Confidence tags: High = ≥20 analysed postings, ≥10 supporting, ≥30% share; Medium = ≥10 analysed and ≥5 supporting; Low = smaller/incomplete sample. See the JSON report for full posting ids and traceability.*

