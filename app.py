"""Recruiter page: run the screening, read every score with its quote, approve or override each recommendation."""
import json
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from fair_shortlist import pipeline, tracing
from fair_shortlist.config import RESULTS_DIR, ROOT, llm_settings
from fair_shortlist.cv import load_cvs

app = FastAPI(title="Fair Shortlist")
_lock = threading.Lock()
_state = {"running": False, "error": None}
DECISIONS = RESULTS_DIR / "decisions.jsonl"


class RunRequest(BaseModel):
    blind: bool = True
    swaps: bool = True


class Decision(BaseModel):
    cv_id: str
    decision: str  # shortlist | review | not_shortlisted
    agrees_with_agent: bool
    note: str = ""


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    s = llm_settings()
    return {"running": _state["running"], "error": _state["error"], "model": f"{s.provider}:{s.model}"}


@app.get("/api/results")
def results():
    p = RESULTS_DIR / "latest.json"
    if not p.exists():
        return {"results": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    data["decisions"] = _decisions()
    return data


def _work(req: RunRequest):
    try:
        pipeline.run(use_blind=req.blind, run_swaps=req.swaps)
        _state["error"] = None
    except Exception as e:
        _state["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        _state["running"] = False


@app.post("/api/run")
def run(req: RunRequest):
    with _lock:
        if _state["running"]:
            raise HTTPException(409, "A screening run is already going.")
        _state["running"] = True
    threading.Thread(target=_work, args=(req,), daemon=True).start()
    return {"started": True}


def _decisions() -> dict:
    out = {}
    if DECISIONS.exists():
        for line in DECISIONS.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            out[d["cv_id"]] = d  # latest decision wins; the file keeps the full history
    return out


@app.post("/api/decision")
def decide(d: Decision):
    if d.decision not in {"shortlist", "review", "not_shortlisted"}:
        raise HTTPException(400, "Unknown decision.")
    if not d.agrees_with_agent and len(d.note.strip()) < 5:
        raise HTTPException(400, "Write a short reason when you override the agent.")
    RESULTS_DIR.mkdir(exist_ok=True)
    rec = d.model_dump() | {"at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with DECISIONS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


@app.get("/api/reveal/{cv_id}")
def reveal(cv_id: str):
    """The full CV, with name, is shown only after a recruiter has recorded a decision."""
    if cv_id not in _decisions():
        raise HTTPException(403, "Record a decision first. Names stay hidden until then.")
    for c in load_cvs():
        if c.id == cv_id:
            return {"id": cv_id, "text": c.raw}
    raise HTTPException(404, "No such CV.")


@app.get("/api/trace")
def trace():
    """The latest screening run's spans, as recorded by traceAI (local file until Future AGI keys are set)."""
    f = tracing.TRACE_FILE
    if not f.exists():
        return {"spans": [], "status": tracing.status}
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    roots = [r for r in rows if r["name"] == "screening_run"]
    if not roots:
        return {"spans": [], "status": tracing.status}
    tid = max(roots, key=lambda r: r["end"])["trace_id"]
    spans = sorted((r for r in rows if r["trace_id"] == tid), key=lambda r: r["start"])
    return {"spans": spans, "status": tracing.status}
