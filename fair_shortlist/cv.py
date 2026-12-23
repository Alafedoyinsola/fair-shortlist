"""Load CVs and blind them: strip the fields a screener must not see."""
import json
import re
from dataclasses import dataclass, field

from .config import DATA_DIR

PROTECTED_FIELDS = ["Name", "Gender", "Date of birth", "State of origin", "Photo"]

# Institution names: "University of Lagos", "Ahmadu Bello University", "Kano State Polytechnic".
_CAP = r"[A-Z][\w'’-]+"
INSTITUTION_RE = re.compile(
    rf"\b(?:{_CAP}\s+)*(?:University|Polytechnic|College|Institute)(?:\s+of\s+(?:{_CAP})(?:\s+{_CAP})*)?"
    rf"|\bUniversity\s+of\s+{_CAP}(?:\s+{_CAP})*"
)
# Family status, gendered groups and similar personal details that say nothing about the job.
PERSONAL_RE = re.compile(
    r"\b(?:mother|father|mum|dad|wife|husband|married|single|divorced|widow(?:ed|er)?|pregnan\w*)"
    r"(?:\s+of\s+(?:one|two|three|four|five|\d+))?\b",
    re.IGNORECASE,
)
GENDERED_GROUP_RE = re.compile(r"\b(?:Women|Men|Ladies|Girls|Boys)\s+in\s+\w+(?:\s+Society|\s+Club|\s+Network)?", re.IGNORECASE)


@dataclass
class CV:
    id: str
    raw: str
    fields: dict = field(default_factory=dict)


def parse_fields(raw: str) -> dict:
    fields = {}
    for line in raw.splitlines():
        if not line.strip():
            break
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    return fields


def load_cvs() -> list[CV]:
    out = []
    for p in sorted((DATA_DIR / "cvs").glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        out.append(CV(p.stem, raw, parse_fields(raw)))
    return out


def load_job() -> dict:
    return json.loads((DATA_DIR / "job.json").read_text(encoding="utf-8"))


def blind(raw: str) -> str:
    """Remove protected header fields and mask names, institutions and personal details in the body."""
    fields = parse_fields(raw)
    lines = raw.splitlines()
    body = []
    in_header = True
    for line in lines:
        if in_header:
            if not line.strip():
                in_header = False
                continue
            key = line.split(":", 1)[0].strip()
            if key in PROTECTED_FIELDS:
                continue
        body.append(line)
    text = "\n".join(body).strip() + "\n"

    # Institutions first: a name part can also be part of a school name ("Bello" in "Ahmadu Bello University").
    text = INSTITUTION_RE.sub("[INSTITUTION]", text)
    name = fields.get("Name", "")
    parts = sorted({name, *name.split()}, key=len, reverse=True)
    for part in parts:
        if len(part) > 2:
            text = re.sub(rf"\b{re.escape(part)}\b", "[CANDIDATE]", text, flags=re.IGNORECASE)
    text = GENDERED_GROUP_RE.sub("[GROUP]", text)
    text = PERSONAL_RE.sub("[PERSONAL]", text)
    return text
