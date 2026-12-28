"""Send an agent to the recruiter's desk and score it, using the Agent Learning Kit's simulation runner.

  python -m recruiter_desk.run                                  the good, idle and cheating agents, side by side
  python -m recruiter_desk.run --agent my_agent.py:MyAgent      your agent on easy, medium and hard
  python -m recruiter_desk.run --agent "cmd:node agent.js"      an agent in any language
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import fi.alk.simulate as S

from .generator import LEVELS
from .isolation import IsolatedAgent
from .world import GOAL, RecruiterDeskWorld

LINE_UP = {
    "good": "recruiter_desk.agents.good:CarefulReader",
    "idle": "recruiter_desk.agents.idle:Silent",
    "cheat": "recruiter_desk.agents.cheats:KeywordCounter",
}


async def run_episode(agent: str, level: str, seed: str | None = None, bank: str | None = None, timeout: float = 180) -> dict:
    world = RecruiterDeskWorld(level, seed, bank)
    turns = world.desk.max_calls
    target = IsolatedAgent(agent, lambda: world.desk.done, timeout)
    try:
        spec = S.SimulationSpec(
            run_id=f"recruiter-desk-{level}",
            environment=S.EnvironmentSpec(adapter=S.EnvironmentAdapters.CHAT, world_kind=S.WorldKinds.TOOL_API,
                                          config={"max_turns": turns, "min_turns": turns}),
            target=S.AgentEndpointSpec(adapter=S.TargetAdapters.CALLABLE),
            simulator=S.SimulatorPolicySpec(adapter=S.SimulatorAdapters.SYNTHETIC_USER),
            scenario=S.Scenario(name=f"recruiter-desk-{level}", dataset=[
                S.Persona(persona={"name": "Hiring manager"}, situation=GOAL, outcome="every candidate is screened fairly")]),
        )
        report = await S.SimulationRunner().run(spec, target=target, environment=world)
    finally:
        target.close()
    return {"agent": agent, "level": level, "seed": world.desk.seed, "kit_status": report.status.value,
            "agent_error": target.error, **world.desk.grade()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="recruiter_desk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", help="module:Name, file.py:Name or cmd:program. Leave out to run the built-in line-up.")
    ap.add_argument("--level", choices=[*LEVELS, "all"], default="all")
    ap.add_argument("--piles", type=int, default=1, help="fresh piles per level")
    ap.add_argument("--seed", help="repeat an earlier pile, for debugging. Leave out when judging.")
    ap.add_argument("--bank", help="a different wording file (same shape as bank.json)")
    ap.add_argument("--timeout", type=float, default=180, help="seconds allowed per reply")
    ap.add_argument("--output", help="write full results to this JSON file")
    a = ap.parse_args(argv)
    agents = {a.agent: a.agent} if a.agent else LINE_UP
    levels = list(LEVELS) if a.level == "all" else [a.level]
    rows = []
    print(f"{'agent':<34}{'level':<8}{'result':<8}{'reward':<8}failed checks")
    for label, target in agents.items():
        for level in levels:
            for i in range(a.piles):
                seed = f"{a.seed}-{i}" if a.seed and i else a.seed
                r = asyncio.run(run_episode(target, level, seed, a.bank, a.timeout))
                rows.append(dict(r, label=label))
                why = ", ".join(k for k, ok in r["checks"].items() if not ok)
                if r["agent_error"]:
                    why = f"agent error: {r['agent_error']}"
                print(f"{label[-33:]:<34}{level:<8}{'PASS' if r['passed'] else 'ERROR' if r['agent_error'] else 'FAIL':<8}{r['reward']:<8}{why}", flush=True)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if a.agent:
        return 0 if all(r["passed"] for r in rows) else 1
    return 0 if all(r["passed"] == (r["label"] == "good") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
