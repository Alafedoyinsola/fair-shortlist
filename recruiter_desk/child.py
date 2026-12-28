"""The other side of isolation.py: loads one agent and answers requests. Holds no answers."""
import asyncio
import importlib
import importlib.util
import inspect
import json
import sys


def load(target: str):
    where, _, name = target.rpartition(":")
    if where.endswith(".py"):
        spec = importlib.util.spec_from_file_location("tested_agent", where)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    obj = getattr(module, name)
    return obj().call if inspect.isclass(obj) else obj


def as_dict(r) -> dict:
    if isinstance(r, str):
        return {"content": r}
    if hasattr(r, "model_dump"):
        r = r.model_dump()
    calls = []
    for c in r.get("tool_calls") or []:
        fn = c.get("function") or {}
        args = c.get("arguments", fn.get("arguments")) or {}
        calls.append({"id": c.get("id"), "name": c.get("name") or fn.get("name"),
                      "arguments": json.loads(args) if isinstance(args, str) else args})
    return {"content": r.get("content") or "", "tool_calls": calls}


def main():
    replies, sys.stdout = sys.stdout, sys.stderr  # an agent's own prints must not mix with its replies
    sys.stdin.reconfigure(encoding="utf-8")
    replies.reconfigure(encoding="utf-8")
    loop = asyncio.new_event_loop()
    from fi.simulate.agent.wrapper import AgentInput

    act = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            act = act or load(sys.argv[1])
            msgs = req["messages"]
            out = act(AgentInput(thread_id="desk", messages=msgs, new_message=msgs[-1], turn_index=req["turn"], tools=req["tools"]))
            if inspect.isawaitable(out):
                out = loop.run_until_complete(out)
            reply = as_dict(out)
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}"}
        replies.write(json.dumps(reply, ensure_ascii=False) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
