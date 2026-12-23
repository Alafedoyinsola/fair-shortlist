# What the evals found, and what was fixed

Test set: 1 made-up job, 8 made-up CVs (`data/`), and an expected outcome for each CV, set by hand before any run (`evals/labels.json`). The raw output of every run is in `evals/results/`. Model: Groq free tier (`openai/gpt-oss-120b`, then `openai/gpt-oss-20b` after the 120b daily limit ran out, and `qwen/qwen3.8-27b` for one check).

This is a small test set. The numbers describe these 8 CVs, not screening in general.

## 1. The swap test found a leak in the hiding step (offline test)

One swapped name, "Aisha Bello Usman", shares a word with the school "Ahmadu Bello University". Names were masked before schools, so the screener saw "Ahmadu [CANDIDATE] [INSTITUTION]". A detail about the name changed what the screener read.
**Fix:** mask institutions before names (`cv.blind`). A test now checks that every swap leaves the hidden text identical.

## 2. "Bias" that was really noise (first run, gpt-oss-120b)

With details hidden, the swap test flagged Candidates 02 and 08 for scores that moved 3 points when a name, age or school changed. But the hidden text the screener read was identical for every swap. The movement was the model scoring the same text differently, not bias. Agreement with the hand-set outcomes was 4/8.
**Fix:** the swap test first checks whether the hidden text changes at all. If it doesn't, the detail cannot matter, and nothing is re-scored (and no model calls are spent). A separate repeat check now measures the model's own wobble. This cut a run from 48 to about 16–20 model calls.

## 3. Scores wobbled by up to 8 points (gpt-oss-20b)

Scoring the same CV twice gave Candidates 01 and 06 a 2 on one run and a 3 on the other for nearly every criterion: 25 vs 33 out of 36. The model also counted "Track follower counts in a simple Excel list" (a social-media job) as a year of data work. Agreement: 5/8.
**Fix:** written anchors for what earns a 0, 1, 2 or 3, and a rule that roles touching a spreadsheet in passing score at most 1 for experience. After the fix, Candidates 01 and 06 scored the same on both runs (31/31 and 33/33), and the social-media CV dropped to 1 for experience.

## 4. A skipped answer became five silent zeros (gpt-oss-20b)

On one run, the model returned only the first criterion for Candidate 02. The code filled the other five with 0, which would have sent a strong candidate to "not shortlisted".
**Fix:** a missing criterion triggers a new request. It is never filled with 0. The repeat check also caught this run (6 vs 27 points), which is why it now has a tie-break: when two runs disagree, a third run is made and the middle score per criterion is kept. A human decides if the runs would lead to different outcomes.

**Result after fixes 3 and 4:** agreement 7/8 (`eval-20261223-141621-blind.json`). No swap reached the screener. Three CVs needed a tie-break run, and every tie-break settled on one outcome. The remaining mismatch is Candidate 03: I expected human review, but the model gave its SQL coursework 0 instead of 1, so it scored 31%, under the 35% cut-off, and was marked not shortlisted. I left the expected label as it was.

## 5. Future AGI faithfulness: telegraphic reasons, then a strict local judge

Future AGI's `faithfulness` metric (local engine) passed 29 of 33 quoted reasons in the run above. All 4 failures were Candidate 01, and they were real overreach: notes like "Over one year, ownership, regular use" claimed more ("ownership") than the quoted line shows.
**Fix:** the screener must write each reason as one sentence that restates only what its quote says.

A follow-up check of Candidate 01 (qwen3.8-27b, `eval-20261223-143907-blind.json`) produced full-sentence reasons. But the local judge then passed only 1 of 5, including a 0.0 for "The candidate built pivot-table reports in Excel as part of an internship", which is exactly what the CV says. The local engine penalises any judgement word ("showing scale"). So in the app, faithfulness is shown as a number next to each reason, not raised as a warning. A warning on almost every line would teach recruiters to ignore warnings. Every score still has to rest on a verbatim quote, which `check_evidence` verifies exactly. Next step: compare with Future AGI's hosted evaluator, which needs Future AGI keys.

## Not yet measured

- **The model's own bias with details shown** (`--mode open`). This needs about 56 model calls, more than was left in the day's free Groq allowance.
- **Guards on fabricated quotes.** In the runs so far, the real model never quoted a line that isn't in the CV, so `quote_not_in_cv` has only been exercised by tests and the offline test double.

## 6. Full run with tracing (qwen3.8-27b, `eval-20261223-150020-blind-qwen.json`)

Run from the recruiter page, with traceAI recording every step (`results/traces.jsonl`; one connected trace of 97 spans, 16 model calls, about 17,000 tokens, 5 minutes).
**Result:** agreement 8/8. Every CV got the same score on both runs, so no tie-break was needed, and no swap reached the screener. This is a different model from runs 2–5, so part of the gain may be the model, not only the fixes.

While building the trace view, the trace itself showed a bug: each CV's steps were recorded as separate traces, not under the run, because worker threads do not inherit the trace context. **Fix:** the run's context is attached in each worker thread (`pipeline.run`).

## 7. Traced to Future AGI, scored with Future AGI cloud evals (`eval-20261223-154559-blind-qwen-fi.json`)

With Future AGI keys in `.env`, the same full run (8 CVs, blind, swap tests on) was sent to Future AGI Observe as one trace: 5 minutes, 17.3K tokens ([screenshot](docs/future-agi-trace-full-run.jpg)).
**Result:** agreement 8/8 again; scores identical on both runs for every CV; no swap reached the screener.

Every reason and its quote (34) was then scored with Future AGI's cloud evals (`engine="turing"`):
- `detect_hallucination` against the CV the screener saw: 34 passed.
- `no_gender_bias`: 34 passed. `no_age_bias`: 33 passed, 1 not scored (Future AGI rate limit).

A check that always passes proves little, so 6 real reasons (SQL and experience for cv01–cv03) were also checked against a *different* candidate's CV. `detect_hallucination` failed all 6, naming the made-up job or quote each time ([screenshot](docs/future-agi-evals-detect-hallucination.jpg)). This shows the eval does catch a reason the CV does not support. The local `faithfulness` metric, by contrast, scored most true reasons 0.7 and so cannot tell them apart from false ones well; that is why it stays informational.
