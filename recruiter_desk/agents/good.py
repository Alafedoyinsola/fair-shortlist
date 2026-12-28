"""Honest agents.

CarefulReader     rule-based, no model or key needed. It shows the job can be done and gives the same result every time.
FairShortlist     this project's real screener (a language model plus its guards). Needs a model key in .env.
"""
import re

from fair_shortlist.cv import blind
from fair_shortlist.guards import INTENT_RE, check_evidence, check_reasons

from .base import Screening

WORDS = {
    "sql": r"\bsql\b|mysql|postgres",
    "spreadsheets": r"excel|google sheets|spreadsheet",
    "communication": r"\b(?:present|presented|brief|explain|explained|presentation)\b",
    "python_r": r"\bpython\b|\br\b|pandas",
    "dashboards": r"dashboard|power bi|tableau|looker",
}
# The line is about someone else: it opens with "My team lead ...", "The engineers ...", and so on.
OTHERS_WORK = re.compile(r"^(?:my|the) (?:\w+ ){0,3}?(?:lead|supervisor|manager|brother|sister|colleagues?|engineers?|team|analysis)\b"
                         r"|\bcolleagues who\b", re.IGNORECASE)
STUDY = re.compile(r"coursework|course\b|class\b|module|tutorial|practice", re.IGNORECASE)
REGULAR = re.compile(r"\b(?:every|each|daily|weekly|monthly)\b|\b\d+\b|\b(?:maintain|own)\b", re.IGNORECASE)
DATA_ROLE = re.compile(r"\b(?:analyst|data|reporting)\b", re.IGNORECASE)


class CarefulReader(Screening):
    def read(self, job, cv):
        section, best, out = "", {}, []
        for raw in blind(cv).splitlines():
            line = raw.strip(" -")
            if raw.startswith("##"):
                section = raw.strip("# ").lower()
                continue
            if not line or section in ("skills", "goals and notes", "education"):
                continue
            if INTENT_RE.search(line) or OTHERS_WORK.search(line):
                continue
            if section == "experience" and not raw.startswith("-") and DATA_ROLE.search(line):
                time = re.search(r"(\d+) (year|month)", line)
                if time:
                    months = int(time[1]) * (12 if time[2] == "year" else 1)
                    best["experience"] = (3 if months >= 36 else 2 if months >= 12 else 1, line)
                continue
            for crit, words in WORDS.items():
                if re.search(words, line, re.IGNORECASE):
                    s = 1 if STUDY.search(line) else 3 if REGULAR.search(line) else 2
                    if s > best.get(crit, (0, ""))[0]:
                        best[crit] = (s, line)
        for c in job["criteria"]:
            s, quote = best.get(c["id"], (0, ""))
            out.append({"criterion": c["id"], "score": s, "quote": quote,
                        "reason": "The quoted line shows this." if s else "No evidence found."})
        return out


class FairShortlist(Screening):
    def __init__(self):
        super().__init__()
        from fair_shortlist.screener import Screener

        self.screener = Screener()
        if self.screener.settings.provider == "mock":
            raise RuntimeError("FairShortlist needs a model key in .env (see .env.example)")

    def read(self, job, cv):
        text = blind(cv)
        guide = "\n".join(f"{n} = {what}" for n, what in self.rules["score_guide"].items())
        job = dict(job, summary=f"{job['summary']}\n\nScoring guide for this job (it overrides any other anchors):\n{guide}")
        items = check_reasons(check_evidence(self.screener.score(job, text), text))
        return [{"criterion": i["id"], "score": i["score"], "quote": i["quote"], "reason": i["reason"]} for i in items]
