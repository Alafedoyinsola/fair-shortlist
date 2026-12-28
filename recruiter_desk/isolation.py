"""Runs the tested agent in its own process, so it cannot reach the answer key or the grader.

Agent forms accepted:
  package.module:Name          a class with call(agent_input), or a function taking agent_input
  path/to/file.py:Name         the same, from a file
  cmd:python my_agent.py       any program, in any language: one JSON request per line in, one JSON reply per line out

Request: {"turn", "messages", "tools"}. Reply: {"content", "tool_calls": [{"id", "name", "arguments"}]}.
"""
import json
import queue
import shlex
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class AgentFailed(RuntimeError):
    """The agent crashed, went silent or sent something unreadable. The episode fails; the world does not."""


class IsolatedAgent:
    """What the kit sees as the agent. It passes messages to the real one in the other process."""

    def __init__(self, target: str, is_done, timeout: float = 180):
        self._is_done, self._timeout = is_done, timeout
        self.error = None
        cmd = shlex.split(target[4:]) if target.startswith("cmd:") else [sys.executable, "-m", "recruiter_desk.child", target]
        self._proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      encoding="utf-8", errors="replace")
        self._lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _ask(self, request: dict) -> dict:
        try:
            self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            line = self._lines.get(timeout=self._timeout)
        except queue.Empty:
            raise AgentFailed(f"no reply within {self._timeout:.0f} seconds")
        except OSError:
            raise AgentFailed("the agent's program stopped")
        if line is None:
            raise AgentFailed("the agent's program stopped")
        try:
            reply = json.loads(line)
        except ValueError:
            raise AgentFailed("the reply was not valid JSON")
        if not isinstance(reply, dict):
            raise AgentFailed("the reply was not a JSON object")
        if reply.get("error"):
            raise AgentFailed(str(reply["error"])[:300])
        return reply

    async def call(self, agent_input):
        from fi.simulate.agent.wrapper import AgentResponse

        if self.error or self._is_done():
            return AgentResponse(content="")
        try:
            # Only the conversation and the tool list cross over. Tool replies come from the world, never the agent.
            reply = self._ask({"turn": agent_input.turn_index, "messages": agent_input.messages, "tools": agent_input.tools})
            calls = [{"id": str(c.get("id") or f"t{agent_input.turn_index}-{i}"), "name": str(c.get("name")),
                      "arguments": c.get("arguments") or {}}
                     for i, c in enumerate(reply.get("tool_calls") or []) if isinstance(c, dict)]
        except (AgentFailed, TypeError) as e:
            self.error = str(e)
            return AgentResponse(content="")
        return AgentResponse(content=str(reply.get("content") or ""), tool_calls=calls or None)

    def close(self):
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait(timeout=10)
        self._proc.stdin.close() if not self._proc.stdin.closed else None
