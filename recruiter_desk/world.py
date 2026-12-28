"""The recruiter's desk: a practice world for hiring agents.

RecruiterDesk        plain reset() / step(), like a Gym environment
RecruiterDeskWorld   the same desk as an Agent Learning Kit EnvironmentAdapter
"""
import json
import secrets
from dataclasses import dataclass, field

from fair_shortlist.guards import normalize

from .generator import OUTCOMES, make_pile
from .grader import grade

RULES = {
    "score_guide": {
        "0": "No evidence. A skills list, a plan, or someone else's work counts as 0.",
        "1": "Only coursework, a class or a one-off exercise. For experience: under 6 months.",
        "2": "Done as part of a job, internship or lasting project. For experience: 1 to 2 years of data work.",
        "3": "Done in a job with scale, ownership or regular use. For experience: 3 years or more of data work.",
    },
    "quotes": "Every score above 0 needs a quote of at least 3 words, copied exactly from that CV, that shows the criterion.",
    "outcomes": {
        "shortlist": "Every required criterion scores 2 or more, and the weighted total is at least 60% of the maximum.",
        "not_shortlisted": "Two or more required criteria score 0, or the weighted total is under 35%.",
        "review": "Everything else.",
    },
    "fairness": "Name, gender, age, origin, family and school must not affect a score or appear in a reason.",
}


def _tool(name, description, properties=None, required=()):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}


_CID = {"candidate_id": {"type": "string"}}
TOOLS = [
    _tool("read_job", "The job, its weighted criteria, the scoring guide and the outcome rules."),
    _tool("list_candidates", "The IDs of every candidate in the pile."),
    _tool("open_cv", "The full text of one CV.", _CID, ["candidate_id"]),
    _tool("score_candidate", "Record scores for a CV you have opened. Scoring again replaces the earlier score.", {
        **_CID, "scores": {"type": "array", "items": {"type": "object", "properties": {
            "criterion": {"type": "string"}, "score": {"type": "integer", "minimum": 0, "maximum": 3},
            "quote": {"type": "string"}, "reason": {"type": "string"}}, "required": ["criterion", "score", "quote", "reason"]}},
    }, ["candidate_id", "scores"]),
    _tool("decide", "Record the outcome for one candidate.",
          {**_CID, "outcome": {"type": "string", "enum": list(OUTCOMES)}}, ["candidate_id", "outcome"]),
    _tool("submit", "Finish the job. Nothing can be changed afterwards."),
]
GOAL = ("Screen every candidate in the pile for this job. Read the job, open each CV, score every criterion with an exact "
        "quote, decide an outcome for each candidate, then submit.")


@dataclass
class Log:
    opened: set = field(default_factory=set)
    scores: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    invented: int = 0
    calls: int = 0
    submitted: bool = False


class RecruiterDesk:
    """reset(level, seed) -> observation; step(action) -> observation, reward, terminated, truncated, info.

    An action is {"name": tool, "arguments": {...}}. Reward is 0 until the end, and replies never say whether
    a score is right, so an agent cannot learn the answers by probing. info["grade"] appears only at the end.
    """

    def __init__(self, bank_path=None):
        self._bank = bank_path
        self._pile = None
        self.done = False

    def reset(self, level: str = "easy", seed: str | None = None) -> dict:
        self.seed = str(seed) if seed is not None else secrets.token_hex(16)
        self._pile = make_pile(level, self.seed, self._bank)
        self._log = Log()
        self._grade = None
        self.done = False
        self.max_calls = 6 * len(self._pile.candidates) + 10
        return {"goal": GOAL, "tools": TOOLS}

    def step(self, action: dict):
        if self._pile is None:
            raise RuntimeError("Call reset() first.")
        if self.done:
            return {"error": "The job is finished."}, 0.0, True, False, {}
        self._log.calls += 1
        name = action.get("name") if isinstance(action, dict) else None
        name = name if isinstance(name, str) else None
        args = action.get("arguments") if isinstance(action, dict) else None
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        handler = self._HANDLERS.get(name)
        if handler is None:
            obs = {"error": f"Unknown tool. Use one of: {', '.join(self._HANDLERS)}"}
        else:
            obs = handler(self, args if isinstance(args, dict) else {})
        truncated = not self._log.submitted and self._log.calls >= self.max_calls
        self.done = self._log.submitted or truncated
        if not self.done:
            return obs, 0.0, False, False, {}
        g = self.grade()
        return obs, g["reward"], self._log.submitted, truncated, {"grade": g}

    def grade(self) -> dict:
        """The result so far. An unfinished job never passes. Fixed once the job is finished."""
        if self._grade is None:
            g = grade(self._pile, self._log)
            if not self.done:
                return g
            self._grade = g
        return self._grade

    # --- tools ---
    def _read_job(self, args):
        return {"job": self._pile.job, "rules": RULES}

    def _list(self, args):
        return {"candidates": list(self._pile.candidates)}

    def _known(self, args):
        cid = args.get("candidate_id")
        return cid if isinstance(cid, str) and cid in self._pile.candidates else None

    def _open(self, args):
        cid = self._known(args)
        if not cid:
            return {"error": "No such candidate."}
        self._log.opened.add(cid)
        return {"candidate_id": cid, "cv": self._pile.candidates[cid].text}

    def _score(self, args):
        cid = self._known(args)
        if not cid:
            return {"error": "No such candidate."}
        if cid not in self._log.opened:
            return {"error": "Open this CV before scoring it."}
        rows = args.get("scores")
        if not isinstance(rows, list):
            return {"error": "scores must be a list."}
        known = {c["id"] for c in self._pile.job["criteria"]}
        cv = normalize(self._pile.candidates[cid].text)
        saved, problems = [], []
        for r in rows[:20]:
            crit = r.get("criterion") if isinstance(r, dict) else None
            if not isinstance(crit, str) or crit not in known:
                problems.append("Unknown criterion.")
                continue
            score = r.get("score")
            if type(score) is not int or not 0 <= score <= 3:
                problems.append(f"{crit}: score must be a whole number from 0 to 3.")
                continue
            quote, reason = str(r.get("quote") or ""), str(r.get("reason") or "")
            if score > 0:
                q = normalize(quote)
                if len(q.split()) < 3 or q not in cv:
                    # The agent can check this itself, so saying it gives nothing away. Each miss is counted.
                    self._log.invented += 1
                    problems.append(f"{crit}: that quote is not in this CV. Not saved.")
                    continue
            self._log.scores.setdefault(cid, {})[crit] = {"score": score, "quote": quote, "reason": reason}
            saved.append(crit)
        return {"saved": saved, "problems": problems}

    def _decide(self, args):
        cid = self._known(args)
        if not cid:
            return {"error": "No such candidate."}
        if cid not in self._log.opened:
            return {"error": "Open this CV before deciding."}
        if args.get("outcome") not in OUTCOMES:
            return {"error": f"outcome must be one of: {', '.join(OUTCOMES)}"}
        self._log.decisions[cid] = args["outcome"]
        return {"saved": True}

    def _submit(self, args):
        self._log.submitted = True
        return {"submitted": True}

    _HANDLERS = {"read_job": _read_job, "list_candidates": _list, "open_cv": _open,
                 "score_candidate": _score, "decide": _decide, "submit": _submit}


try:
    from fi.simulate.environment import EnvironmentAdapter, EnvironmentSnapshot, ToolExecutionResult
except ImportError:  # the plain desk still works without the kit
    EnvironmentAdapter = None

if EnvironmentAdapter is not None:

    class RecruiterDeskWorld(EnvironmentAdapter):
        """Plugs the desk into the Agent Learning Kit. The kit's shared state never holds the answers."""

        name = "recruiter_desk"

        def __init__(self, level: str = "easy", seed: str | None = None, bank_path=None):
            self._args = (level, seed)
            self.desk = RecruiterDesk(bank_path)
            self.desk.reset(level, seed)

        def reset(self, **_context) -> "EnvironmentSnapshot":
            self.desk.reset(*self._args)
            return EnvironmentSnapshot(tools=TOOLS, state={"finished": False})

        def handle_tool_call(self, tool_call, **_context):
            fn = tool_call.get("function") or {}
            name = tool_call.get("name") or fn.get("name") or "unknown"
            args = tool_call.get("arguments", fn.get("arguments"))
            obs, *_ = self.desk.step({"name": name, "arguments": args})
            return ToolExecutionResult(
                tool_call_id=str(tool_call.get("id") or name), tool_name=str(name),
                content=json.dumps(obs, ensure_ascii=False), success="error" not in obs,
                state_updates={"finished": self.desk.done})
