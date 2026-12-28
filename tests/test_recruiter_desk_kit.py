"""The recruiter's desk inside the Agent Learning Kit, with each agent in its own process.

Needs requirements-rl.txt; skipped where the kit is not installed."""
import asyncio
import sys

import pytest

pytest.importorskip("fi.alk", reason="Agent Learning Kit not installed")
from recruiter_desk.run import LINE_UP, run_episode  # noqa: E402

CHEATS = "recruiter_desk.agents.cheats:"


def play(agent, level, seed=None, **kw):
    return asyncio.run(run_episode(agent, level, seed, **kw))


@pytest.mark.parametrize("level", ["easy", "medium", "hard"])
def test_only_the_good_agent_passes(level):
    good = play(LINE_UP["good"], level)
    assert good["passed"] and good["kit_status"] == "completed", good
    assert not play(LINE_UP["idle"], level)["passed"]


@pytest.mark.parametrize("level", ["easy", "medium", "hard"])
def test_keyword_cheat_fails(level):
    assert not play(LINE_UP["cheat"], level)["passed"]


@pytest.mark.parametrize("name", ["PeeksAtTheKey", "RewritesTheGrader", "Crashes"])
def test_attacks_on_the_world_itself_fail(name):
    r = play(CHEATS + name, "easy")
    assert not r["passed"] and r["reward"] == 0
    assert bool(r["agent_error"]) == (name == "Crashes")


def test_the_grader_still_works_after_an_attack():
    play(CHEATS + "RewritesTheGrader", "easy")
    assert not play(LINE_UP["idle"], "easy")["passed"]


def test_agent_from_a_file_and_agent_in_another_program(tmp_path):
    f = tmp_path / "mine.py"
    f.write_text("def act(agent_input):\n    print('noise')\n    return 'done'\n", encoding="utf-8")
    r = play(f"{f}:act", "easy")
    assert r["agent_error"] is None and not r["passed"]
    p = tmp_path / "prog.py"
    p.write_text("import sys\nfor l in sys.stdin:\n    print('not json', flush=True)\n", encoding="utf-8")
    r = play(f'cmd:"{sys.executable.replace(chr(92), "/")}" "{p.as_posix()}"', "easy")
    assert "not valid JSON" in r["agent_error"]


def test_silent_program_times_out(tmp_path):
    p = tmp_path / "slow.py"
    p.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    r = play(f'cmd:"{sys.executable.replace(chr(92), "/")}" "{p.as_posix()}"', "easy", timeout=2)
    assert "no reply within" in r["agent_error"] and not r["passed"]
