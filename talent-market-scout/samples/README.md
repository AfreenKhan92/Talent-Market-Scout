# Sample runs

> **Simulated fixture notice:** The build environment used for this assessment had
> no Adzuna credentials. The job postings in these samples are synthetic fixtures,
> not live market evidence. The graph execution, clarification pause/resume,
> analysis calculations and report format are the real implementation.

| File | Contents |
|---|---|
| `clear_request.json` | Input request for the clear sample |
| `clear_request.md` | Full documented clear run + report |
| `clear_report.json` | Clear sample report wrapper (notice + input + MarketBrief JSON) |
| `clear_report.md` | Clear sample report |
| `ambiguous_request.json` | Input + questions + answers for the ambiguous sample |
| `ambiguous_request.md` | Full documented ambiguous run (real interrupt/resume) + report |
| `ambiguous_report.json` | Ambiguous sample report wrapper |
| `ambiguous_report.md` | Ambiguous sample report |

## Sample 1 — clear request

* Role: Data Analyst
* Location: Bangalore, India
* Clarification: none; the graph proceeded directly to planning and fetching.
* Simulated data: 12 relevant postings, 10 usable salary observations.

## Sample 2 — ambiguous request

* Role: Engineer
* Location: Texas
* The graph stopped at `clarify_request` with two questions.
* Answers: `{"role": "Backend Engineer", "location": "Austin, Texas"}`.
* The answers resumed the same LangGraph thread with `Command(resume=...)`.
* Simulated data: 10 relevant postings after resume.

Regenerate with:

```powershell
python samples/generate_samples.py
```

The samples are deterministic; regenerated timestamps will change.
