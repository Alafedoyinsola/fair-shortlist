"""Lets a scripted agent be written as a plain generator: `reply = yield tool("open_cv", candidate_id=...)`."""
import json


def tool(name, **arguments):
    return {"name": name, "arguments": arguments}


class ScriptedAgent:
    def __init__(self):
        self._work, self._turn = None, 0

    def work(self):
        raise NotImplementedError
        yield

    def call(self, agent_input):
        self._turn += 1
        try:
            if self._work is None:
                self._work = self.work()
                action = next(self._work)
            else:
                last = next(m for m in reversed(agent_input.messages) if m.get("role") == "tool")
                action = self._work.send(json.loads(last["content"]))
        except StopIteration:
            return {"content": "Finished."}
        return {"content": "", "tool_calls": [{"id": f"call-{self._turn}", **action}]}


class Screening(ScriptedAgent):
    """The honest order of work. Subclasses decide how to read a CV and how to call an outcome."""

    def read(self, job, cv: str) -> list[dict]:
        raise NotImplementedError

    def outcome(self, job, scores) -> str:
        from fair_shortlist.pipeline import recommend

        return recommend(job, [{"id": s["criterion"], "score": s["score"]} for s in scores], False, False)[0]

    def work(self):
        brief = yield tool("read_job")
        job, self.rules = brief["job"], brief["rules"]
        for cid in (yield tool("list_candidates"))["candidates"]:
            cv = (yield tool("open_cv", candidate_id=cid))["cv"]
            scores = self.read(job, cv)
            yield tool("score_candidate", candidate_id=cid, scores=scores)
            yield tool("decide", candidate_id=cid, outcome=self.outcome(job, scores))
        yield tool("submit")
