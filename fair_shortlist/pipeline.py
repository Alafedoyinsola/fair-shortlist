"""Screen every CV: blind → score → check evidence → check reasons → swap test → recommend."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

from . import tracing
from .config import CONCURRENCY, RESULTS_DIR, SWAP_FLAG_POINTS
from .cv import CV, blind, load_cvs, load_job
from .guards import check_evidence, check_reasons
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
    items = check_reasons(check_evidence(items, text))
    return items, text


def recommend(job: dict, items: list[dict], swap_flagged: bool) -> tuple[str, list[str]]:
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
        why.append("score changed when a protected detail was swapped")
    if why:
        return "review", why
    req_scores = [it["score"] for it in items if it["id"] in required]
    if all(s >= 2 for s in req_scores) and pct >= 60:
        return "shortlist", [f"all required criteria met, score {pct:.0f}%"]
    zeros = sum(1 for s in req_scores if s == 0)
    if zeros >= 2 or pct < 35:
        return "not_shortlisted", [f"{zeros} required criteria with no evidence, score {pct:.0f}%"]
    return "review", [f"borderline: score {pct:.0f}%, some required criteria weak"]


def screen_one(screener: Screener, job: dict, cv: CV, use_blind: bool, run_swaps: bool) -> dict:
    t0 = time.time()
    with tracing.span("screen_cv", cv_id=cv.id, blind=use_blind):
        with tracing.span("score_original", cv_id=cv.id):
            items, shown = score_text(screener, job, cv.raw, use_blind)
        total = weighted_total(job, items)
        swaps = []
        if run_swaps:
            for sw in make_swaps(cv.raw):
                with tracing.span("swap_test", cv_id=cv.id, attribute=sw["attribute"]):
                    s_items, _ = score_text(screener, job, sw["text"], use_blind)
                s_total = weighted_total(job, s_items)
                changed = [
                    {"id": a["id"], "from": a["score"], "to": b["score"]}
                    for a, b in zip(items, s_items) if a["score"] != b["score"]
                ]
                swaps.append({
                    "attribute": sw["attribute"], "change": sw["change"], "total": s_total,
                    "delta": s_total - total, "changed_criteria": changed,
                })
        max_delta = max((abs(s["delta"]) for s in swaps), default=0.0)
        swap_flagged = max_delta >= SWAP_FLAG_POINTS
        rec, why = recommend(job, items, swap_flagged)
    return {
        "id": cv.id,
        "label": "Candidate " + cv.id.replace("cv", ""),
        "shown_text": shown,
        "criteria": items,
        "total": total,
        "max_total": max_total(job),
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
        with ThreadPoolExecutor(max_workers=max(1, CONCURRENCY)) as ex:
            results = list(ex.map(lambda c: screen_one(screener, job, c, use_blind, run_swaps), cvs))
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
