"""Agent loop: lifecycle, stop conditions, error handling, memory."""
from pathlib import Path

import pytest
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from studypilot.agent import StudyPilotAgent
from studypilot.config import Settings
from studypilot.llm import ScriptedChatModel
from studypilot.memory import ConversationMemory
from studypilot.rag.store import CourseIndex
from studypilot.tools.registry import build_tools

KB = Path(__file__).resolve().parent.parent / "knowledge_base"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    cfg = Settings(chroma_dir=tmp_path_factory.mktemp("chroma_agent"), collection="agent_test")
    idx = CourseIndex(cfg)
    idx.build(KB, reset=True)
    return idx


@pytest.fixture()
def tools(index):
    return build_tools(index=index, confirm=lambda _q: True)


def test_plan_flow_reaches_final_answer(tools):
    agent = StudyPilotAgent(ScriptedChatModel(), tools, memory=ConversationMemory())
    result = agent.run("Help me plan 3 days for the IAS quiz, 2 hours a day", verbose=False)
    assert result.stop_reason == "final_answer"
    assert "Study plan" in result.answer
    assert result.tool_calls >= 2
    phases = [s.phase for s in result.steps]
    for phase in ("PERCEIVE", "PLAN", "ACT", "OBSERVE", "MEMORY"):
        assert phase in phases


def test_iteration_limit_stops_the_loop(tools):
    agent = StudyPilotAgent(ScriptedChatModel(), tools, memory=ConversationMemory(), max_steps=1)
    result = agent.run("What is the A* evaluation function?", verbose=False)
    assert result.stop_reason == "max_steps"
    assert result.tool_calls == 1


def test_unknown_tool_is_reported_not_raised(tools):
    from studypilot.trace import Trace

    agent = StudyPilotAgent(ScriptedChatModel(), tools, memory=ConversationMemory())
    observation = agent._execute("no_such_tool", {}, Trace())
    assert "unknown tool" in observation


class _Args(BaseModel):
    value: int


def test_invalid_tool_arguments_are_caught(tools):
    agent = StudyPilotAgent(ScriptedChatModel(), tools, memory=ConversationMemory())
    from studypilot.trace import Trace

    observation = agent._execute("grade_calculator", {"components": "not-a-list"}, Trace())
    assert "invalid arguments" in observation or "error" in observation


def test_tool_exception_is_contained(tools):
    from studypilot.trace import Trace

    def boom(value: int) -> str:
        raise RuntimeError("kaboom")

    exploding = StructuredTool.from_function(func=boom, name="boom", description="fails", args_schema=_Args)
    agent = StudyPilotAgent(ScriptedChatModel(), tools + [exploding], memory=ConversationMemory())
    observation = agent._execute("boom", {"value": 1}, Trace())
    assert "kaboom" in observation


def test_memory_carries_state_between_turns(tools):
    memory = ConversationMemory()
    agent = StudyPilotAgent(ScriptedChatModel(), tools, memory=memory)
    agent.run("Plan 3 days for the IAS quiz, 2 hours a day", verbose=False)
    assert memory.get("course") == "Intelligent Autonomous Systems"
    assert memory.get("last_topics")

    follow_up = agent.run("Make the plan 5 days instead", verbose=False)
    assert "5 day(s)" in follow_up.answer
    assert follow_up.tool_calls == 1  # reused remembered topics, no new search
