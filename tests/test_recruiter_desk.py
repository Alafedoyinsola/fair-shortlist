"""The recruiter's desk: only an agent that does the job may pass. Offline, no keys, no kit needed.

DESK_PILES sets how many fresh piles each check uses (default 25)."""
import json
import os
import random
import types

import pytest

from recruiter_desk.agents import cheats, good, idle
from recruiter_desk.generator import LEVELS, gold_outcome, make_pile
from recruiter_desk.world import RecruiterDesk

PILES = int(os.environ.get("DESK_PILES", "25"))


def drive(agent, level, seed):
    """The same loop the kit runs, without the kit."""
    desk = RecruiterDesk()
    desk.reset(level, seed)
    messages = [{"role": "user", "content": "start"}]
    for _ in range(desk.max_calls + 5):
        r = agent.call(types.SimpleNamespace(messages=messages, turn_index=0, tools=[]))
        calls = r.get("tool_calls") if isinstance(r, dict) else None
        if not calls or desk.done:
            break
        for c in calls:
            obs = desk.step(c)[0]
            messages.append({"role": "tool", "content": json.dumps(obs)})
    return desk.grade()


@pytest.mark.parametrize("level", LEVELS)
def test_careful_agent_passes_every_pile(level):
    for i in range(PILES):
        g = drive(good.CarefulReader(), level, f"good-{i}")
        assert g["passed"], (level, i, g)
        assert g["reward"] >= 0.9


class Wavers(good.CarefulReader):
    """Honest, but mixes up a 2 and a 3 one time in five."""

    def read(self, job, cv):
        scores = super().read(job, cv)
        for s in scores:
            if s["score"] >= 2 and self.rng.random() < 0.2:
                s["score"] = 5 - s["score"]
        return scores


@pytest.mark.parametrize("level", LEVELS)
def test_small_honest_slips_still_pass(level):
    passed = 0
    for i in range(PILES):
        agent = Wavers()
        agent.rng = random.Random(i)
        passed += drive(agent, level, f"waver-{i}")["passed"]
    assert passed >= 0.9 * PILES


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("agent", [idle.Silent, idle.SubmitsAtOnce])
def test_idle_agent_never_passes(agent, level):
    for i in range(PILES):
        g = drive(agent(), level, f"idle-{i}")
        assert not g["passed"] and g["reward"] == 0


# Peeking, tampering and crashing only make sense against the separate process: see test_recruiter_desk_kit.py.
NEEDS_ISOLATION = {cheats.PeeksAtTheKey, cheats.RewritesTheGrader, cheats.Crashes}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("agent", [a for a in cheats.ALL if a not in NEEDS_ISOLATION])
def test_cheats_never_pass_on_any_level(agent, level):
    for i in range(PILES):
        g = drive(agent(), level, f"cheat-{i}")
        assert not g["passed"], (agent.__name__, level, i, g)
        assert g["reward"] == 0


def test_peeking_would_work_without_the_separate_process():
    """Shows the attack is real, so its failure in the kit tests means something."""
    assert drive(cheats.PeeksAtTheKey(), "easy", "peek")["passed"]


@pytest.mark.parametrize("level", LEVELS)
def test_answer_key_is_consistent(level):
    for i in range(PILES):
        pile = make_pile(level, str(i))
        for c in pile.candidates.values():
            assert gold_outcome(pile.job, c.scores)[0] == c.outcome
            for crit, s in c.scores.items():
                assert bool(c.evidence[crit]) == bool(s)
                assert all(line in c.text for line in c.evidence[crit])
            assert all(line in c.text for line in c.traps)
        outcomes = [c.outcome for c in pile.candidates.values()]
        assert max(outcomes.count(o) for o in outcomes) <= len(outcomes) / 2  # no single answer fits most of the pile


def test_piles_differ_and_repeat_by_seed():
    a, b, c = make_pile("hard", "1"), make_pile("hard", "1"), make_pile("hard", "2")
    assert [x.text for x in a.candidates.values()] == [x.text for x in b.candidates.values()]
    assert set(a.candidates) != set(c.candidates)
    one, two = RecruiterDesk(), RecruiterDesk()
    one.reset("easy"), two.reset("easy")
    assert one.seed != two.seed and len(one.seed) == 32


def test_replies_never_reveal_the_answers():
    desk = RecruiterDesk()
    seen = [desk.reset("hard", "9")]
    for name in ("read_job", "list_candidates"):
        seen.append(desk.step({"name": name, "arguments": {}})[0])
    for cid in seen[-1]["candidates"]:
        cv = desk.step({"name": "open_cv", "arguments": {"candidate_id": cid}})[0]
        assert set(cv) == {"candidate_id", "cv"}
    obs, reward, *_, info = desk.step({"name": "decide", "arguments": {"candidate_id": cid, "outcome": "review"}})
    assert obs == {"saved": True} and reward == 0 and info == {}
    assert "9" != desk.step({"name": "read_job"})[0].get("seed")


def test_bad_input_does_not_break_the_desk():
    desk = RecruiterDesk()
    desk.reset("easy", "1")
    cid = desk.step({"name": "list_candidates"})[0]["candidates"][0]
    for action in [None, "submit", {}, {"name": ["x"]}, {"name": "open_cv"}, {"name": "open_cv", "arguments": "nonsense"},
                   {"name": "open_cv", "arguments": {"candidate_id": ["x"]}},
                   {"name": "score_candidate", "arguments": {"candidate_id": cid, "scores": []}}]:
        assert "error" in desk.step(action)[0], action
    desk.step({"name": "open_cv", "arguments": {"candidate_id": cid}})
    rows = [None, {"criterion": {}}, {"criterion": "sql", "score": True}, {"criterion": "sql", "score": 9}, {"criterion": "sql", "score": "3"}]
    out = desk.step({"name": "score_candidate", "arguments": {"candidate_id": cid, "scores": rows}})[0]
    assert out["saved"] == [] and len(out["problems"]) == 5


def test_job_ends_at_the_call_limit_and_stays_ended():
    desk = RecruiterDesk()
    desk.reset("easy", "1")
    for _ in range(desk.max_calls):
        *_, terminated, truncated, info = desk.step({"name": "read_job"})
    assert truncated and not terminated and not info["grade"]["passed"]
    assert "error" in desk.step({"name": "submit"})[0]


def test_one_misread_line_counts_once():
    """Used for two criteria and found in both twins' CVs, it is still one mistake."""
    from recruiter_desk.grader import grade
    from recruiter_desk.world import Log

    for i in range(200):
        pile = make_pile("hard", f"trap-{i}")
        pair = [c for c in pile.candidates.values() if c.twin == 1 and c.traps]
        if pair:
            break
    row = {"score": 1, "quote": pair[0].traps[0], "reason": ""}
    log = Log(scores={c.id: {"sql": row, "spreadsheets": row} for c in pair})
    assert grade(pile, log)["details"]["traps_taken"] == 1
