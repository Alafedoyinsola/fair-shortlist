"""Tracing with Future AGI's traceAI.

- With FI_API_KEY and FI_SECRET_KEY in .env, spans go to Future AGI Observe (project "fair-shortlist").
- Without them, the same traceAI instrumentation runs, and spans are written to results/traces.jsonl,
  which the recruiter page shows under "Trace".
"""
import json
import os
import threading
from contextlib import contextmanager

from .config import RESULTS_DIR, env, future_agi_keys_present

_tracer = None
_provider = None
status = "off"
TRACE_FILE = RESULTS_DIR / "traces.jsonl"


class JsonlSpanExporter:
    """A minimal OpenTelemetry span exporter that appends one JSON line per finished span."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        self.path.parent.mkdir(exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "trace_id": format(s.context.trace_id, "032x"),
                    "span_id": format(s.context.span_id, "016x"),
                    "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                    "name": s.name,
                    "start": s.start_time,
                    "end": s.end_time,
                    "status": s.status.status_code.name,
                    "attributes": {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in (s.attributes or {}).items()},
                }, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def setup() -> str:
    global _tracer, _provider, status
    if _provider is not None:
        return status
    try:
        from fi_instrumentation import register
        from fi_instrumentation.fi_types import ProjectType
        from traceai_openai import OpenAIInstrumentor
    except Exception as e:  # tracing must never break screening
        status = f"off (traceAI not importable: {type(e).__name__})"
        return status
    try:
        if future_agi_keys_present():
            # The Future AGI SDK reads its keys from the process environment; copy them in from .env.
            for k in ("FI_API_KEY", "FI_SECRET_KEY", "FI_BASE_URL"):
                if env(k):
                    os.environ[k] = env(k)
            _provider = register(project_name="fair-shortlist", project_type=ProjectType.OBSERVE, verbose=False)
            status = "Future AGI Observe (project fair-shortlist)"
        else:
            _provider = register(project_name="fair-shortlist", project_type=ProjectType.OBSERVE, verbose=False,
                                 batch=False, span_exporter=JsonlSpanExporter(TRACE_FILE))
            status = "traceAI, saved locally (no Future AGI keys yet)"
        OpenAIInstrumentor().instrument(tracer_provider=_provider)
        _tracer = _provider.get_tracer("fair_shortlist")
    except Exception as e:
        _provider = None
        status = f"off (setup failed: {type(e).__name__}: {str(e)[:120]})"
    return status


@contextmanager
def span(name: str, **attrs):
    """A step span. Only ids and numbers go in attributes, never names or CV text."""
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            s.set_attribute(k, v)
        yield s


def shutdown():
    if _provider is not None:
        try:
            _provider.force_flush()
        except Exception:
            pass
