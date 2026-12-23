"""Run the agent on the labelled test set and write the scores to evals/results/.

Measures:
  1. Agreement with hand-set labels (evals/labels.json).
  2. Mistakes the guards caught: quotes not in the CV, plans credited as evidence, protected details in reasons.
  3. Swap-test stability, with blinding on and (optionally) off, per protected attribute.
  4. Future AGI faithfulness eval of every reason + quote against the CV the screener saw.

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
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x] or None
    labels = {k: v for k, v in json.loads((ROOT / "evals" / "labels.json").read_text()).items() if not k.startswith("_")}

    if a.from_file:
        path = Path(a.from_file)
        report = json.loads(path.read_text(encoding="utf-8"))
        for run in report["runs"]:
            pairs = [(f"{c['reason']} Evidence quoted: \"{c['quote']}\"", r["shown_text"])
                     for r in run["results"] for c in r["criteria"] if c["quote"]]
            run["summary"]["future_agi_faithfulness"] = fi_faithfulness(pairs)
            print(json.dumps({k: v for k, v in run["summary"]["future_agi_faithfulness"].items() if k != "scores"}, indent=2))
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
        report["runs"].append({"summary": summary, "results": run["results"]})
        print(json.dumps(summary, indent=2))
        # Save after every mode, so a rate limit in a later mode does not lose this one.
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
