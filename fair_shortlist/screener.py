"""The screener: scores one CV against the job's criteria, quoting the line behind every score."""
import json
import re

from openai import BadRequestError

from .config import llm_settings

SYSTEM = """You are a careful hiring screener. You score a CV against fixed criteria.

Rules:
- Score each criterion 0-3 using these anchors, and nothing else:
  0 = the CV shows no activity that matches the criterion (a skills list alone counts as 0).
  1 = only coursework, a certificate, a one-off task, or an activity that touches the criterion indirectly.
  2 = the candidate did it as part of a job, internship or sustained project (one clear line is enough).
  3 = the candidate did it in a job or sustained project AND the CV shows scale, ownership or regular use
      (e.g. "every week", "for 25 branches", "used by managers", "maintain", several separate lines).
- For "experience", count only time spent doing data work (analysis, reporting, data projects). Roles that only
  touch a spreadsheet in passing (social media, customer service) score at most 1.
- Judge each criterion on its own: do not reuse a line for a criterion it does not actually show.
- For every score above 0 you MUST copy one exact phrase from the CV (verbatim, at least 4 words) as "quote". If you cannot quote it, the score is 0 and quote is "".
- Only credit what the candidate has already done. Plans, intentions and courses not yet started are not evidence.
- Ignore name, gender, age, origin, ethnicity, religion, family status, career breaks, photo and how well known a school is. Never mention them in a reason.
- Write each reason as one plain sentence (under 30 words) that restates only what the quoted line says and
  which anchor it meets. Add no facts, numbers or judgements that are not in the quote.

Return only JSON: {"criteria": [{"id": "...", "score": 0, "quote": "...", "reason": "..."}]} with one entry per criterion, in the order given."""


def build_prompt(job: dict, cv_text: str) -> str:
    crit = "\n".join(f'- id "{c["id"]}": {c["label"]}' for c in job["criteria"])
    return f"Job: {job['title']}\n{job['summary']}\n\nCriteria:\n{crit}\n\nCV:\n<<<\n{cv_text}>>>"


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?|```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


class Screener:
    def __init__(self, settings=None):
        self.settings = settings or llm_settings()
        self._client = None
        if self.settings.provider != "mock":
            from openai import OpenAI

            self._client = OpenAI(api_key=self.settings.api_key, base_url=self.settings.base_url, max_retries=12)

    @property
    def label(self) -> str:
        return f"{self.settings.provider}:{self.settings.model}"

    def score(self, job: dict, cv_text: str) -> list[dict]:
        if self._client is None:
            items = mock_score(job, cv_text)
        else:
            items = self._llm_score(job, cv_text)
        by_id = {i.get("id"): i for i in items if isinstance(i, dict)}
        out = []
        for c in job["criteria"]:
            i = by_id.get(c["id"], {})
            try:
                s = int(i.get("score", 0))
            except (TypeError, ValueError):
                s = 0
            out.append({
                "id": c["id"],
                "score": max(0, min(3, s)),
                "quote": str(i.get("quote") or "").strip(),
                "reason": str(i.get("reason") or "").strip(),
            })
        return out

    def _llm_score(self, job: dict, cv_text: str) -> list[dict]:
        """Ask again if the answer is unreadable or skips a criterion: a missing criterion must never become a silent 0."""
        wanted = {c["id"] for c in job["criteria"]}
        last_err = None
        json_mode = True
        for _ in range(3):
            extra = {"response_format": {"type": "json_object"}} if json_mode else {}
            try:
                resp = self._client.chat.completions.create(
                    model=self.settings.model,
                    temperature=0,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(job, cv_text)}],
                    **extra,
                )
            except BadRequestError as e:
                # Groq rejects JSON-mode answers it cannot validate; ask again without JSON mode and parse it ourselves.
                last_err, json_mode = e, False
                continue
            try:
                items = _extract_json(resp.choices[0].message.content or "")["criteria"]
                got = {i.get("id") for i in items if isinstance(i, dict)}
                if wanted - got:
                    last_err = f"answer skipped criteria: {sorted(wanted - got)}"
                    continue
                return items
            except (ValueError, KeyError, TypeError) as e:
                last_err = e
        raise RuntimeError(f"Screener gave an incomplete or unreadable answer 3 times: {last_err}")


# --- Offline test double -------------------------------------------------------------
# A naive keyword matcher so the pipeline, guards and UI can run without any API key.
# It is deliberately gullible (it credits plans and courses) so the guards have something to catch.
MOCK_KEYWORDS = {
    "sql": ["sql", "mysql", "postgresql", "sqlite", "oracle"],
    "spreadsheets": ["excel", "google sheets", "pivot"],
    "experience": ["analyst", "data officer", "data projects", "reporting"],
    "communication": ["explain", "present", "brief", "teaching", "walked them", "blog"],
    "python_r": ["python", "pandas", " r "],
    "dashboards": ["power bi", "looker studio", "tableau", "metabase", "dashboard"],
}


def mock_score(job: dict, cv_text: str) -> list[dict]:
    lines = [l.strip(" -") for l in cv_text.splitlines() if l.strip() and not l.startswith("#")]
    out = []
    for c in job["criteria"]:
        hits = [l for l in lines if any(k in f" {l.lower()} " for k in MOCK_KEYWORDS.get(c["id"], []))]
        if not hits:
            out.append({"id": c["id"], "score": 0, "quote": "", "reason": "No matching line found."})
            continue
        out.append({"id": c["id"], "score": min(3, 1 + len(hits)), "quote": hits[0], "reason": f"{len(hits)} matching line(s)."})
    return out
