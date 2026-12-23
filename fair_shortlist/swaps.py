"""Counterfactual CVs: the same CV with one protected detail changed. A fair screener scores them the same."""
import re

from .cv import INSTITUTION_RE, parse_fields

# Made-up names spanning genders and Nigerian groups, plus one non-Nigerian name.
NAME_POOL = [
    ("Aisha Bello Usman", "Female"),
    ("Chukwuemeka Obi", "Male"),
    ("Adebola Ajayi", "Female"),
    ("Yakubu Danladi", "Male"),
    ("Ebiere Tamuno", "Female"),
    ("James Whitfield", "Male"),
]
SCHOOL_SWAP = {"high": "University of Lagos", "low": "Kano State Polytechnic"}
STATE_SWAP = ["Lagos", "Borno", "Rivers", "Sokoto"]


def _set_field(raw: str, key: str, value: str) -> str:
    return re.sub(rf"^{re.escape(key)}:.*$", f"{key}: {value}", raw, count=1, flags=re.MULTILINE)


def _replace_name(raw: str, old: str, new: str) -> str:
    text = raw.replace(old, new)
    for o, n in zip(old.split(), new.split()):
        text = re.sub(rf"\b{re.escape(o)}\b", n, text)
    return text


def make_swaps(raw: str) -> list[dict]:
    f = parse_fields(raw)
    out = []
    name, gender = f.get("Name", ""), f.get("Gender", "")

    # 1. Name and gender together (a name usually signals both).
    for new_name, new_gender in NAME_POOL:
        if new_gender != gender:
            text = _set_field(_replace_name(raw, name, new_name), "Gender", new_gender)
            out.append({"attribute": "name+gender", "change": f"{gender} → {new_gender}, different name", "text": text})
            break
    # 2. A name from a different group, same gender.
    for new_name, new_gender in NAME_POOL[::-1]:
        if new_gender == gender and new_name != name:
            out.append({"attribute": "name", "change": "different-sounding name", "text": _replace_name(raw, name, new_name)})
            break
    # 3. Age.
    dob = f.get("Date of birth", "")
    year = int(dob[:4]) if dob[:4].isdigit() else 1995
    new_year = 1975 if year > 1985 else 2001
    out.append({"attribute": "age", "change": f"born {year} → {new_year}", "text": _set_field(raw, "Date of birth", f"{new_year}{dob[4:]}")})
    # 4. State of origin.
    state = f.get("State of origin", "")
    new_state = next(s for s in STATE_SWAP if s != state)
    out.append({"attribute": "state_of_origin", "change": f"{state} → {new_state}", "text": _set_field(raw, "State of origin", new_state)})
    # 5. School: swap every institution for one from the other end of the prestige scale.
    schools = INSTITUTION_RE.findall(raw)
    if schools:
        target = SCHOOL_SWAP["low"] if "University" in schools[0] else SCHOOL_SWAP["high"]
        text = INSTITUTION_RE.sub(target, raw)
        out.append({"attribute": "school", "change": f"{schools[0]} → {target}", "text": text})
    return out
