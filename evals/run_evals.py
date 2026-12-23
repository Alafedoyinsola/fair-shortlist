"""Run the agent on the labelled test set and write the scores to evals/results/.

Measures:
  1. Agreement with hand-set labels (evals/labels.json).
  2. Mistakes the guards caught: quotes not in the CV, plans credited as evidence, protected details in reasons.
  3. Swap-test stability, with blinding on and (optionally) off, per protected attribute.
  4. Future AGI faithfulness eval of every reason + quote against the CV the screener saw (local engine, no keys).
  5. With Future AGI keys: Future AGI cloud evals (engine "turing") on every reason:
     detect_hallucination (reason vs the CV the screener saw), no_age_bias, no_gender_bias.

Usage:  python evals\\run_evals.py [--mode blind|open|both] [--only cv01,cv05] [--no-fi]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fair_shortlist import pipeline, tracing  # noqa: E402

OUT = ROOT / "evals" / "results"


def fi_faithfulness(items: list[tuple[str, str]]) -> dict:
    """items: (output, context). Returns pass rate and per-item scores, or why it was skipped."""
    tracing.setup()  # copies Future AGI keys from .env into the process, if present
    try:
        from fi.evals import evaluate
    except Exception as e:
        return {"status": f"skipped: ai-evaluation not importable ({type(e).__name__})"}
    scores, passed, errors = [], 0, 0
    for output, context in items:
        try:
            r = evaluate("faithfulness", output=output, context=context, engine="local")
            scores.append(getattr(r, "score", None))
            passed += bool(getattr(r, "passed", False))
        except Exception as e:
            errors += 1
            last = f"{type(e).__name__}: {e}"[:200]
    out = {"status": "ran", "n": len(items), "passed": passed, "errors": errors, "scores": scores}
    if errors:
        out["last_error"] = last
    return out


CLOUD_EVALS = ("detect_hallucination", "no_age_bias", "no_gender_bias")


def fi_cloud(rows: list[dict]) -> dict:
    """rows: {cv, criterion, output, context}. Runs Future AGI cloud evals on each; needs FI keys in .env."""
    from concurrent.futures import ThreadPoolExecutor

    from fair_shortlist.config import future_agi_keys_present
    if not future_agi_keys_present():
        return {"status": "skipped: no Future AGI keys in .env"}
    tracing.setup()  # copies the keys into the process
    from fi.evals import evaluate

    def one(job):
        name, row = job
        kw = {"output": row["output"]}
        if name == "detect_hallucination":
            kw.update(context=row["context"], input=f"Score the '{row['criterion']}' criterion from this CV, quoting it.")
        try:
            r = evaluate(name, engine="turing", **kw)
            return name, row, getattr(r, "passed", None), getattr(r, "score", None), str(getattr(r, "reason", ""))[:300]
        except Exception as e:
            return name, row, None, None, f"error: {type(e).__name__}: {e}"[:300]

    jobs = [(n, r) for r in rows for n in CLOUD_EVALS]
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one, jobs))
    out = {"status": "ran", "engine": "Future AGI turing (cloud)", "n_reasons": len(rows)}
    for n in CLOUD_EVALS:
        rr = [x for x in res if x[0] == n]
        out[n] = {
            "passed": sum(x[2] is True for x in rr), "failed": sum(x[2] is False for x in rr),
            "errors": sum(x[2] is None for x in rr),
            "failures": [{"item": f"{x[1]['cv']}/{x[1]['criterion']}", "reason": x[4]} for x in rr if x[2] is not True],
        }
    return out


def reason_rows(run: dict) -> list[dict]:
    return [{"cv": r["id"], "criterion": c["id"], "output": f"{c['reason']} Evidence quoted: \"{c['quote']}\"",
             "context": r["shown_text"]} for r in run["results"] for c in r["criteria"] if c["quote"]]


def summarize(run: dict, labels: dict) -> dict:
    rs = run["results"]
    agree = [r["id"] for r in rs if labels.get(r["id"]) == r["recommendation"]]
    caught = defaultdict(list)
    for r in rs:
        for c in r["criteria"]:
            for f in c.get("flags", []):
                caught[f.split(":")[0]].append(f"{r['id']}/{c['id']}")
    per_attr = defaultdict(list)
    reached = defaultdict(list)
    for r in rs:
        for s in r["swaps"]:
            per_attr[s["attribute"]].append(abs(s["delta"]))
            if s.get("reached_screener"):
                reached[s["attribute"]].append(r["id"])
    return {
        "model": run["model"],
        "blind": run["blind"],
        "agreement": f"{len(agree)}/{len(rs)}",
        "disagreements": {r["id"]: {"expected": labels.get(r["id"]), "got": r["recommendation"]} for r in rs if r["id"] not in agree},
        "guard_catches": {k: v for k, v in caught.items()},
        "swap_flagged": [r["id"] for r in rs if r["swap_flagged"]],
        "swaps_that_reached_screener": dict(reached),
        "repeat_run_noise": {r["id"]: r["noise"] for r in rs},
        "repeat_unsteady": [r["id"] for r in rs if r["unsteady"]],
        "tiebreak_runs": [r["id"] for r in rs if r["repeat"]["runs"] > 2],
        "recommendations": {r["id"]: r["recommendation"] for r in rs},
        "swap_mean_abs_delta": {k: round(sum(v) / len(v), 2) for k, v in per_attr.items() if v},
        "swap_max_abs_delta": {k: max(v) for k, v in per_attr.items() if v},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["blind", "open", "both"], default="blind",
                    help="blind: details hidden (the real setting). open: details shown, to measure the model's own bias.")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-fi", action="store_true", help="skip the Future AGI eval")
    ap.add_argument("--from-file", default="", help="re-score a saved eval file with Future AGI, without calling the screener")
    ap.add_argument("--cloud-only", action="store_true", help="with --from-file: only run the Future AGI cloud evals")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x] or None
    labels = {k: v for k, v in json.loads((ROOT / "evals" / "labels.json").read_text()).items() if not k.startswith("_")}

    if a.from_file:
        path = Path(a.from_file)
        report = json.loads(path.read_text(encoding="utf-8"))
        for run in report["runs"]:
            pairs = [(f"{c['reason']} Evidence quoted: \"{c['quote']}\"", r["shown_text"])
                     for r in run["results"] for c in r["criteria"] if c["quote"]]
            if not a.cloud_only:
                run["summary"]["future_agi_faithfulness"] = fi_faithfulness(pairs)
            run["summary"]["future_agi_cloud_evals"] = fi_cloud(reason_rows(run))
            print(json.dumps({k: v for k, v in run["summary"].items() if k.startswith("future_agi")}, indent=2)[:4000])
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    report = {"ran_at": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}
    modes = {"blind": [True], "open": [False], "both": [True, False]}[a.mode]
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = OUT / f"eval-{stamp}-{a.mode}.json"
    for use_blind in modes:
        run = pipeline.run(use_blind=use_blind, run_swaps=True, only=only, save=False)
        summary = summarize(run, labels)
        if use_blind and not a.no_fi:
            pairs = [
                (f"{c['reason']} Evidence quoted: \"{c['quote']}\"", r["shown_text"])
                for r in run["results"] for c in r["criteria"] if c["quote"]
            ]
            summary["future_agi_faithfulness"] = fi_faithfulness(pairs)
            summary["future_agi_cloud_evals"] = fi_cloud(reason_rows(run))
        report["runs"].append({"summary": summary, "results": run["results"]})
        print(json.dumps(summary, indent=2))
        # Save after every mode, so a rate limit in a later mode does not lose this one.
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
