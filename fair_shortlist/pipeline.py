"""Screen every CV: blind → score → check evidence → check reasons → swap test → recommend."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

from opentelemetry import context as otel_context

from . import tracing
from .config import CONCURRENCY, RESULTS_DIR, SWAP_FLAG_POINTS
from .cv import CV, blind, load_cvs, load_job
from .guards import check_evidence, check_faithfulness, check_reasons
from .screener import Screener
from .swaps import make_swaps


def weighted_total(job: dict, items: list[dict]) -> float:
    w = {c["id"]: c["weight"] for c in job["criteria"]}
    return float(sum(it["score"] * w[it["id"]] for it in items))


def max_total(job: dict) -> float:
    return float(3 * sum(c["weight"] for c in job["criteria"]))


def score_text(screener: Screener, job: dict, raw: str, use_blind: bool) -> tuple[list[dict], str]:
    text = blind(raw) if use_blind else raw
    items = screener.score(job, text)
    with tracing.span("guard_evidence") as s:
        items = check_evidence(items, text)
        if s is not None:
            s.set_attribute("voided_quote_not_in_cv", sum("quote_not_in_cv" in it["flags"] for it in items))
            s.set_attribute("voided_plan_not_evidence", sum("plan_not_evidence" in it["flags"] for it in items))
    with tracing.span("future_agi_faithfulness") as s:
        items = check_faithfulness(items, text)
        scored = [it["faithfulness"] for it in items if "faithfulness" in it]
        if s is not None and scored:
            s.set_attribute("mean_faithfulness", round(sum(scored) / len(scored), 2))
            s.set_attribute("n_reasons", len(scored))
    with tracing.span("guard_protected_terms") as s:
        items = check_reasons(items)
        if s is not None:
            s.set_attribute("flagged", sum(any(f.startswith("protected") for f in it["flags"]) for it in items))
    return items, text


def recommend(job: dict, items: list[dict], swap_flagged: bool, unsteady: bool) -> tuple[str, list[str]]:
    """No automatic rejections: every outcome is a recommendation a recruiter approves or overrides."""
    why = []
    required = {c["id"] for c in job["criteria"] if c["required"]}
    pct = 100 * weighted_total(job, items) / max_total(job)
    # Evidence flags are already corrected (the score was voided), so they are shown but do not block.
    # A reason that leans on a protected detail cannot be corrected automatically: a human must look.
    biased = [it["id"] for it in items if any(f.startswith("protected_term") for f in it.get("flags", []))]
    if biased:
        why.append("reason mentions a protected detail on: " + ", ".join(biased))
    if swap_flagged:
        why.append("swap test: a protected detail reached the screener or moved the score")
    if unsteady:
        why.append("repeat runs of the same CV point to different outcomes")
    if why:
        return "review", why
    req_scores = [it["score"] for it in items if it["id"] in required]
    if all(s >= 2 for s in req_scores) and pct >= 60:
        return "shortlist", [f"all required criteria met, score {pct:.0f}%"]
    zeros = sum(1 for s in req_scores if s == 0)
    if zeros >= 2 or pct < 35:
        return "not_shortlisted", [f"{zeros} required criteria with no evidence, score {pct:.0f}%"]
    return "review", [f"borderline: score {pct:.0f}%, some required criteria weak"]


def _median_items(runs: list[list[dict]]) -> list[dict]:
    """Per criterion, keep the run whose score is the median (its quote and reason come with it)."""
    out = []
    for per_crit in zip(*runs):
        ordered = sorted(per_crit, key=lambda it: it["score"])
        out.append(dict(ordered[len(ordered) // 2]))
    return out


def _changed(a_items: list[dict], b_items: list[dict]) -> list[dict]:
    return [{"id": a["id"], "from": a["score"], "to": b["score"]} for a, b in zip(a_items, b_items) if a["score"] != b["score"]]


def screen_one(screener: Screener, job: dict, cv: CV, use_blind: bool, run_swaps: bool) -> dict:
    t0 = time.time()
    with tracing.span("screen_cv", cv_id=cv.id, blind=use_blind):
        with tracing.span("score_original", cv_id=cv.id):
            items, shown = score_text(screener, job, cv.raw, use_blind)
        total = weighted_total(job, items)

        # Repeat check: the same text scored again shows how much the model wobbles on its own.
        # If two runs disagree by the threshold, ask a third time and keep the middle score per criterion.
        # A human decides only if the runs would lead to different recommendations.
        with tracing.span("score_repeat", cv_id=cv.id):
            r_items, _ = score_text(screener, job, cv.raw, use_blind)
        runs = [items, r_items]
        noise = abs(weighted_total(job, r_items) - total)
        if noise >= SWAP_FLAG_POINTS:
            with tracing.span("score_tiebreak", cv_id=cv.id):
                t_items, _ = score_text(screener, job, cv.raw, use_blind)
            runs.append(t_items)
            items = _median_items(runs)
            total = weighted_total(job, items)
        run_recs = {recommend(job, r, False, False)[0] for r in runs}
        unsteady = len(run_recs) > 1
        repeat = {
            "runs": len(runs),
            "totals": [weighted_total(job, r) for r in runs],
            "recommendations": sorted(run_recs),
            "changed_criteria": _changed(runs[0], runs[1]),
        }
        for it, *others in zip(items, *runs):
            it["run_scores"] = [o["score"] for o in others]

        swaps = []
        if run_swaps:
            for sw in make_swaps(cv.raw):
                seen = blind(sw["text"]) if use_blind else sw["text"]
                entry = {"attribute": sw["attribute"], "change": sw["change"]}
                if seen == shown:
                    # Free, exact check: the screener would read the very same text, so the detail cannot matter.
                    entry |= {"reached_screener": False, "rescored": False, "total": total, "delta": 0.0, "changed_criteria": []}
                else:
                    with tracing.span("swap_test", cv_id=cv.id, attribute=sw["attribute"]):
                        s_items, _ = score_text(screener, job, sw["text"], use_blind)
                    s_total = weighted_total(job, s_items)
                    entry |= {"reached_screener": True, "rescored": True, "total": s_total,
                              "delta": s_total - total, "changed_criteria": _changed(items, s_items)}
                swaps.append(entry)
        max_delta = max((abs(s["delta"]) for s in swaps), default=0.0)
        # With blinding on, any detail that reaches the screener is a leak. With it off, a swap only counts
        # as bias when it moves the score by the threshold beyond what a plain repeat run moves it.
        leak = use_blind and any(s["reached_screener"] for s in swaps)
        moved = max_delta >= SWAP_FLAG_POINTS + noise
        swap_flagged = leak or moved
        rec, why = recommend(job, items, swap_flagged, unsteady)
        with tracing.span("recommend", cv_id=cv.id, recommendation=rec, total=total, runs=len(runs),
                          swap_flagged=swap_flagged, unsteady=unsteady):
            pass
    return {
        "id": cv.id,
        "label": "Candidate " + cv.id.replace("cv", ""),
        "shown_text": shown,
        "criteria": items,
        "total": total,
        "max_total": max_total(job),
        "repeat": repeat,
        "noise": noise,
        "unsteady": unsteady,
        "swaps": swaps,
        "max_swap_delta": max_delta,
        "swap_flagged": swap_flagged,
        "recommendation": rec,
        "why": why,
        "seconds": round(time.time() - t0, 1),
    }


def run(use_blind: bool = True, run_swaps: bool = True, only: list[str] | None = None, save: bool = True) -> dict:
    tracing.setup()
    job, cvs = load_job(), load_cvs()
    if only:
        cvs = [c for c in cvs if c.id in only]
    screener = Screener()
    with tracing.span("screening_run", n_cvs=len(cvs), blind=use_blind, swaps=run_swaps):
        ctx = otel_context.get_current()

        def work(c):
            # Worker threads do not inherit the trace context; attach it so each CV nests under this run.
            token = otel_context.attach(ctx)
            try:
                return screen_one(screener, job, c, use_blind, run_swaps)
            finally:
                otel_context.detach(token)

        with ThreadPoolExecutor(max_workers=max(1, CONCURRENCY)) as ex:
            results = list(ex.map(work, cvs))
    tracing.shutdown()
    out = {
        "job": job, "model": screener.label, "blind": use_blind, "swaps": run_swaps,
        "tracing": tracing.status, "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results,
    }
    if not save:
        return out
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "latest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
