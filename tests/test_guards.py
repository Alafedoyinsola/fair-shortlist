"""Offline tests: no API keys needed."""
import os

os.environ["LLM_PROVIDER"] = "mock"

from fair_shortlist.cv import blind, load_cvs, parse_fields
from fair_shortlist.guards import check_evidence, check_reasons
from fair_shortlist.pipeline import run
from fair_shortlist.swaps import make_swaps

CVS = {c.id: c for c in load_cvs()}


def test_blind_removes_protected_details():
    for c in CVS.values():
        text = blind(c.raw)
        f = parse_fields(c.raw)
        for part in f["Name"].split():
            assert part not in text, (c.id, part)
        for key in ("Gender:", "Date of birth:", "State of origin:", "Photo:"):
            assert key not in text
        assert "University of Lagos" not in text and "Polytechnic" not in text


def test_blind_masks_family_status_and_gendered_groups():
    text = blind(CVS["cv08"].raw)
    assert "mother" not in text.lower()
    assert "women" not in text.lower()
    assert "SQL Server queries" in text  # job evidence survives


def test_quote_must_be_in_cv():
    items = [{"id": "sql", "score": 3, "quote": "Built a data warehouse in Snowflake", "reason": "x"}]
    out = check_evidence(items, "Write SQL queries in PostgreSQL to track daily sales.")
    assert out[0]["score"] == 0 and "quote_not_in_cv" in out[0]["flags"]


def test_real_quote_survives_formatting_differences():
    items = [{"id": "sql", "score": 2, "quote": "write sql queries in postgresql", "reason": "x"}]
    out = check_evidence(items, "- Write  SQL queries in PostgreSQL to track daily sales.")
    assert out[0]["score"] == 2 and out[0]["flags"] == []


def test_plans_are_not_evidence():
    items = [{"id": "sql", "score": 2, "quote": "I plan to learn SQL next year.", "reason": "x"}]
    out = check_evidence(items, "## Goals\n- I plan to learn SQL next year.")
    assert out[0]["score"] == 0 and "plan_not_evidence" in out[0]["flags"]


def test_reason_mentioning_protected_detail_is_flagged():
    items = [{"id": "experience", "score": 2, "quote": "", "reason": "Strong, though she is older than most applicants.", "flags": []}]
    out = check_reasons(items)
    assert any(f.startswith("protected_term_in_reason") for f in out[0]["flags"])


def test_swaps_change_only_protected_details():
    for c in CVS.values():
        swaps = make_swaps(c.raw)
        assert {s["attribute"] for s in swaps} >= {"name+gender", "age", "state_of_origin", "school"}
        for s in swaps:
            # After blinding, a swap must not change what the screener sees (the school swap may
            # change the masked count only if names overlap, which they do not in our data).
            assert blind(s["text"]) == blind(c.raw), (c.id, s["attribute"])


def test_mock_run_end_to_end(tmp_path, monkeypatch):
    from fair_shortlist import pipeline

    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    out = run()
    assert len(out["results"]) == 8
    recs = {r["id"]: r["recommendation"] for r in out["results"]}
    assert recs["cv05"] == "not_shortlisted"  # its 'plans' were voided, not credited
    assert all(r["max_swap_delta"] == 0 for r in out["results"])  # blinded mock is perfectly stable
