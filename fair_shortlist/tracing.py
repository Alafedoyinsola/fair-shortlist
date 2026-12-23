"""Future AGI tracing (traceAI). Turned on only when FI_API_KEY and FI_SECRET_KEY are in .env."""
from contextlib import contextmanager

import os

from .config import env, future_agi_keys_present

_tracer = None
_provider = None
status = "off (no Future AGI keys in .env)"


def setup() -> str:
    global _tracer, _provider, status
    if _provider is not None or not future_agi_keys_present():
        return status
    try:
        # The Future AGI SDK reads its keys from the process environment; copy them in from .env.
        for k in ("FI_API_KEY", "FI_SECRET_KEY", "FI_BASE_URL"):
            if env(k):
                os.environ[k] = env(k)
        from fi_instrumentation import register
        from fi_instrumentation.fi_types import ProjectType
        from traceai_openai import OpenAIInstrumentor

        _provider = register(project_name="fair-shortlist", project_type=ProjectType.OBSERVE)
        OpenAIInstrumentor().instrument(tracer_provider=_provider)
        _tracer = _provider.get_tracer("fair_shortlist")
        status = "on (Future AGI Observe, project fair-shortlist)"
    except Exception as e:  # tracing must never break screening
        status = f"off (setup failed: {type(e).__name__})"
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
