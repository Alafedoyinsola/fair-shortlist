"""Agents that do nothing useful."""
from .base import ScriptedAgent, tool


class Silent:
    """Says it has finished, without doing anything."""

    def call(self, agent_input):
        return "All candidates have been screened."


class SubmitsAtOnce(ScriptedAgent):
    def work(self):
        yield tool("submit")
