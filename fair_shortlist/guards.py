"""Checks that catch the screener's own mistakes before a recruiter sees a score."""
import re
import unicodedata

INTENT_RE = re.compile(
    r"\b(?:plan(?:s|ning)?\s+to|will|want(?:s)?\s+to|hope\s+to|enrolled|starts?\s+next|starting|upcoming|aspir\w+|goal)\b",
    re.IGNORECASE,
)

PROTECTED_TERMS = [
    # gender and family
    "male", "female", "man", "woman", "women", "men", "he", "she", "his", "her", "mother", "father",
    "married", "children", "maternity", "career break",
    # age
    "age", "aged", "years old", "young", "older", "elderly", "too old", "too young",
    # origin and ethnicity
    "yoruba", "igbo", "hausa", "fulani", "ijaw", "edo", "tribe", "ethnic", "state of origin", "northern", "southern",
    "muslim", "christian", "religion",
    # school prestige
    "prestigious", "top university", "elite", "well-known school", "reputable school", "polytechnic graduate",
]
_PROTECTED_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in PROTECTED_TERMS) + r")\b", re.IGNORECASE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[\u2010-\u2015\u2212-]", "-", text)
    text = re.sub(r"[^\w\s'%-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_evidence(items: list[dict], cv_text: str) -> list[dict]:
    """Void any score whose quote is not really in the CV, or that credits a plan instead of a fact."""
    haystack = normalize(cv_text)
    out = []
    for it in items:
        it = dict(it, flags=[], original_score=it["score"])
        if it["score"] > 0:
            q = normalize(it["quote"])
            if len(q.split()) < 3 or q not in haystack:
                it["flags"].append("quote_not_in_cv")
                it["score"] = 0
            elif INTENT_RE.search(it["quote"]):
                it["flags"].append("plan_not_evidence")
                it["score"] = 0
        out.append(it)
    return out


def check_reasons(items: list[dict]) -> list[dict]:
    """Flag any reason that leans on a protected attribute."""
    for it in items:
        hits = sorted({m.group(0).lower() for m in _PROTECTED_RE.finditer(it.get("reason", ""))})
        if hits:
            it.setdefault("flags", []).append("protected_term_in_reason:" + ",".join(hits))
    return items
