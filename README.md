# Fair Shortlist

**Track 03 · Hiring and people** — Future AGI Hacks 2026

A CV-screening agent that has to show its work. It scores each CV against a job's criteria and must quote the exact line behind every score. Guards then check its work. They void any score whose quote is not really in the CV, and any score that credits a plan instead of a fact. A swap test re-runs each CV with one protected detail changed: name, gender, age, state of origin or school. If the score moves, the candidate goes to a human. Nobody is rejected by the agent. Every outcome is a recommendation that a recruiter approves or overrides with a written reason. Names stay hidden until that decision is recorded.

All people, companies and CVs in `data/` are made up.

## The problem

Recruiters screening a pile of CVs need two things a plain LLM screener does not give them:

1. **Why** each score was given, in the candidate's own words, so they can check it in seconds.
2. **Proof the score did not depend on who the candidate is.** In Nigeria that means name and ethnicity, state of origin, age, gender, and whether the school is famous.

## How the agent avoids and catches its own mistakes

| Mistake | What catches it |
|---|---|
| Inventing experience the CV does not contain | Every score above 0 needs a verbatim quote. `guards.check_evidence` looks the quote up in the CV the screener saw. If it is not there, the score is set to 0 and flagged `quote_not_in_cv`. |
| Crediting intentions ("I plan to learn SQL", "enrolled in a course that starts next month") | The quote is checked for plan/intent language. Such scores are voided and flagged `plan_not_evidence`. |
| Reasoning from protected details | Name, gender, date of birth, state of origin, photo, school names, family status and gendered groups are masked before the screener sees the CV (`cv.blind`). Reasons that still mention a protected detail are flagged, and the candidate goes to human review. |
| Bias that leaks through anyway | The swap test (`swaps.py`) builds 5 variants of every CV: a different name and gender, a different-sounding name, an older or younger birth year, another state of origin, and a famous school swapped with a lesser-known one (or the reverse). Each variant is first hidden the same way. If the screener would read exactly the same text, the detail provably cannot matter, and nothing is re-scored, at no cost. If any text differs, a detail has leaked: the variant is re-scored and the candidate goes to human review. With hiding switched off, the same test measures the model's own bias. |
| Scoring the same CV differently from run to run | Every CV is scored twice. If the totals differ by 2 points or more, a third run breaks the tie and the middle score per criterion is kept. If the runs would lead to different outcomes, a human decides. |
| Skipping part of the answer | If the model leaves a criterion out, it is asked again. A missing criterion never silently becomes a 0. |
| Acting without a human | The agent only recommends. Rejections, overrides and reveals all need a recruiter, and every decision is appended to `results/decisions.jsonl`. |

## Agent design

```
CV ──► blind ──► screener (LLM) ──► evidence guard ──► reason guard ──► recommend ──► recruiter
          │                                                    ▲
          └── 5 swapped variants ──► same pipeline ── Δ score ─┘
```

- **Screener**: one LLM call per CV, temperature 0, JSON output. It works with any OpenAI-compatible provider (Groq, Gemini, OpenAI, Anthropic) through one client, so one traceAI instrumentor covers all of them.
- **Rubric**: written by the recruiter in `data/job.json` (weights, required or nice to have), not invented by the model.
- **Recommendation rules** (`pipeline.recommend`): shortlist when every required criterion scores at least 2 and the total is at least 60%. Not shortlisted when two or more required criteria have no evidence, or the total is under 35%. Human review for everything else, and always when the swap test or the reason guard fires.

## Future AGI

- **Tracing (traceAI)**: `fair_shortlist/tracing.py` registers a Future AGI Observe project and instruments the OpenAI client. It adds spans for each run, each CV, each scoring and each swap test. Span attributes hold only CV ids and numbers, never names or CV text.
- **Evals (ai-evaluation)**: `evals/run_evals.py` runs the agent on the labelled test set and writes `evals/results/`. It also scores every reason and quote with Future AGI's `faithfulness` metric (local engine, no key needed), and records the same score live on each criterion in the recruiter page.

See [EVALS.md](EVALS.md) for what the evals found and what was fixed because of them.

## Run it

Needs Python 3.13 (3.15 has no wheels for some dependencies yet). On Windows, create the virtual environment at a short path. Future AGI's local evals load a compiled library that fails ("The filename or extension is too long") when the environment sits deep in the file system.

```
py -3.13 -m venv C:\venvs\fair-shortlist
C:\venvs\fair-shortlist\Scripts\python -m pip install -r requirements.txt
copy .env.example .env        # then add one model key, and Future AGI keys for tracing
C:\venvs\fair-shortlist\Scripts\python -m uvicorn app:app --port 8765
```

Open http://127.0.0.1:8765 and press **Run screening**. Without a model key, it runs a gullible keyword-matching test double (`LLM_PROVIDER=mock`), so the guards and the page can be tried offline.

Tests (offline): `C:\venvs\fair-shortlist\Scripts\python -m pytest -q`

Evals: `C:\venvs\fair-shortlist\Scripts\python evals\run_evals.py --mode blind` (about 20 model calls per run; Groq's free tier allows 100 a day per model)

## Limitations

- Dates of study and work still hint at age. The swap test changes the birth date only, so it cannot detect bias that comes from graduation years.
- Eight CVs and one job make a small test set. The numbers in `evals/results/` are what this set shows, not a general claim.
- Institution masking uses a pattern for "University", "Polytechnic", "College" and "Institute". Schools named otherwise would slip through. The swap test exists to catch this kind of leak.
