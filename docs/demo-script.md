# Fair Shortlist: demo video script (about 2 min 40 s)

All people, companies and CVs in the demo are made up. Speak slowly; the words below run about 2 minutes 30 seconds at a calm pace.

**Before recording**
- Start the app (`python -m uvicorn app:app --port 8765`) and open http://127.0.0.1:8765. Keep the last real run on screen; don't press **Run screening** while recording (a run takes 5 minutes).
- If you approve anyone while practising, delete `results/decisions.jsonl` and reload, so every candidate shows "Awaiting decision" again.
- Have these tabs ready, in order: the app, Future AGI **Tracing → fair-shortlist** (full-run trace open), Future AGI **Evals → Detect Hallucination → Usage**, the GitHub repo.
- Browser zoom about 110%, so text is readable on a phone.
- Record with the Windows Snipping Tool (Record) or Xbox Game Bar (Win + Alt + R). Both are free and already on Windows 11.

---

### 1. The problem (0:00 – 0:20)
**Screen:** the app's top: title and the four stat boxes.

> Recruiters are starting to let AI read CVs. Two things go wrong. The AI makes up evidence: it says someone "led SQL projects" when the CV never says so. And it picks up on names, age, gender or which school someone went to.
> Fair Shortlist is a screening agent built so that it can't do either without being caught.

### 2. Every score needs a quote (0:20 – 0:55)
**Screen:** click **Candidate 08** to open the details. Point at the criteria table.

> Here's one candidate. For each requirement in the job, the agent gives a score from 0 to 3, but only with a line quoted word for word from the CV.
> A guard then checks that the quote really is in the CV. If it isn't, or if it's a plan like "I want to learn SQL", the score is thrown out. No quote, no points.

**Screen:** scroll to "What the screener saw".

> And this is all the model ever sees. Name, gender, date of birth, state of origin, photo and school are hidden. This candidate took a five-year career break, and her CV says why: she's a mother of two. The screener sees the break, but never the reason. It scored her on her work: 36 out of 36.

### 3. Testing itself for bias (0:55 – 1:25)
**Screen:** scroll to the swap-test table.

> Hiding details only helps if nothing slips through. So for every candidate, the agent runs a swap test. It changes the name and gender, age, state of origin and school, and checks whether anything it can see changed.
> In the last run, none of the 40 swaps reached the screener. If one ever does, it re-scores the CV, and if the score moves, the candidate goes to a human.

**Screen:** point at the repeat-check line.

> It also scores every CV twice. If the two runs disagree, it runs a tie-break and takes the middle score, so one unlucky answer can't decide anyone's future.

### 4. The human decides (1:25 – 1:45)
**Screen:** point at the override note box ("Reason for override, required to override"). Then click **Approve**, then **Show full CV**.

> The agent only recommends. The recruiter approves, or overrides with a written reason. Only after a decision does the name appear.

### 5. Future AGI: traces and evals (1:45 – 2:25)
**Screen:** Future AGI tracing tab, full-run trace. Click down the trace tree: screen_cv → score_original → ChatCompletion → guard_evidence.

> Every run is traced with Future AGI's traceAI. This is one full run: 8 candidates, every model call, every guard and every swap test, in one trace.

**Screen:** Detect Hallucination usage tab. Point at the green rows, then the six red ones.

> Then Future AGI's evals check the agent's own reasons. Detect Hallucination passed all 34 reasons from this run. To prove the check isn't just saying yes, I gave it six real reasons against the wrong candidate's CV. It caught all six.

**Screen:** scroll the app to "Trace of the last run" for two seconds.

> The traces also showed me a bug: each candidate's steps were being recorded as separate traces, not under the run. I fixed it, and the fix is written up in the repo.

### 6. Close (2:25 – 2:40)
**Screen:** the GitHub repo page.

> On 8 test CVs with outcomes I set by hand, the agent agreed 8 out of 8. It's a small test set, and the repo says what it doesn't measure yet.
> Fair Shortlist: no evidence, no score; no hidden detail, no bias. Thanks for watching.

---

**Numbers used above, and where they come from:** `evals/results/eval-20261223-154559-blind-qwen-fi.json` (8/8 agreement, 0 of 40 swaps reached the screener, 34/34 detect_hallucination, 6/6 negative controls caught), and Candidate 08's 36/36 in the same run. If you record after a new run, check the numbers still match.
