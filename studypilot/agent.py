"""The agent loop.

LangChain gives us the model, the message types, the tool schemas and tool
binding. The loop itself is written out explicitly because the course requires
the lifecycle to be *visible*: perceive -> plan -> act -> observe -> memory ->
stop, with a hard iteration limit and graceful failure at every step.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from studypilot.config import Settings, settings as default_settings
from studypilot.memory import ConversationMemory
from studypilot.prompts import system_prompt as build_system_prompt
from studypilot.schemas import AgentResult, ReviewSummary
from studypilot.trace import Trace


class StudyPilotAgent:
    def __init__(
        self,
        llm: BaseChatModel,
        tools: list[BaseTool],
        memory: ConversationMemory | None = None,
        cfg: Settings | None = None,
        max_steps: int | None = None,
    ):
        self.cfg = cfg or default_settings
        self.llm = llm
        self.tools = tools
        self.tool_map: dict[str, BaseTool] = {t.name: t for t in tools}
        self.memory = memory or ConversationMemory(self.cfg.memory_turns)
        self.max_steps = max_steps or self.cfg.max_steps

    # ------------------------------------------------------------------
    def run(self, goal: str, verbose: bool = True) -> AgentResult:
        started = time.time()
        trace = Trace()

        # ---- PERCEIVE ------------------------------------------------
        trace.add(
            0,
            "PERCEIVE",
            "goal received",
            f"{goal}\nmemory: {len(self.memory.turns)} turn(s) | "
            f"state: {self.memory.state or 'empty'}",
        )
        messages: list[Any] = [
            SystemMessage(content=build_system_prompt(self.memory.state_block(), self._step_hint())),
            *self.memory.as_messages(),
            HumanMessage(content=goal),
        ]

        model = self.llm.bind_tools(self.tools)
        answer = ""
        stop_reason = "max_steps"
        step = 0

        while step < self.max_steps:
            step += 1
            # ---- PLAN: ask the model what to do next ----------------
            try:
                response: AIMessage = self._call_model(model, messages)
            except Exception as exc:  # model failure -> graceful stop
                stop_reason = "model_error"
                answer = (
                    "The model call failed, so I stopped instead of guessing. "
                    f"Reason: {exc.__class__.__name__}. Nothing was written."
                )
                trace.add(step, "STOP", "model error", str(exc))
                break

            messages.append(response)

            if not response.tool_calls:
                answer = self._content(response)
                stop_reason = "final_answer"
                trace.add(step, "PLAN", "model answered without tools", self._short(answer))
                break

            trace.add(
                step,
                "PLAN",
                f"model chose {len(response.tool_calls)} tool call(s)",
                ", ".join(c["name"] for c in response.tool_calls),
            )

            # ---- ACT + OBSERVE -------------------------------------
            for call in response.tool_calls:
                name = call.get("name", "")
                args = call.get("args", {}) or {}
                trace.add(step, "ACT", f"{name}({self._short(json.dumps(args, ensure_ascii=False), 220)})")
                observation = self._execute(name, args, trace)
                trace.tool_calls += 1
                trace.add(step, "OBSERVE", f"{name} returned {len(observation)} chars", self._short(observation, 260))
                messages.append(
                    ToolMessage(content=observation, name=name, tool_call_id=call.get("id", ""))
                )
        else:
            trace.add(step, "STOP", "iteration limit reached", f"max_steps={self.max_steps}")

        if not answer:
            answer = (
                f"I stopped after {self.max_steps} steps without a final answer. "
                "Here is what I gathered so far - say 'continue' and I will pick it up."
            )

        # ---- MEMORY ---------------------------------------------------
        self.memory.add_turn(goal, answer)
        if trace.sources:
            self.memory.set("last_sources", ", ".join(trace.sources[:4]))
        trace.add(
            step,
            "MEMORY",
            "turn stored",
            f"{len(self.memory.turns)} turn(s) in the window | stop reason: {stop_reason}",
        )

        result = AgentResult(
            goal=goal,
            answer=answer,
            steps=trace.events,
            stop_reason=stop_reason,
            tool_calls=trace.tool_calls,
            sources=trace.sources,
            elapsed_s=round(time.time() - started, 2),
        )
        if verbose:
            print(trace.pretty())
        self.last_trace = trace
        return result

    # ------------------------------------------------------------------
    def review(self, result: AgentResult) -> ReviewSummary:
        """Structured output: a Pydantic summary of the run.

        With a real provider the model fills it in through
        ``with_structured_output``. Offline (scripted model) it is derived from
        the trace, so the report can still show the same shape.
        """
        tools_used = [e.title.split("(")[0] for e in result.steps if e.phase == "ACT"]
        prompt = (
            "Summarise this agent run as structured data.\n"
            f"Goal: {result.goal}\nAnswer: {result.answer}\n"
            f"Tools used: {tools_used}\nSources: {result.sources}"
        )
        try:
            structured = self.llm.with_structured_output(ReviewSummary)
            out = structured.invoke(prompt)
            if isinstance(out, ReviewSummary):
                return out
        except Exception:  # provider without structured output -> derive it from the trace
            pass
        return ReviewSummary(
            goal_understood=result.goal,
            tools_used=tools_used,
            sources=result.sources,
            answer_summary=self._short(result.answer, 300),
            next_steps=["Save the plan as a file", "Re-run with the real model provider"],
        )

    # ------------------------------------------------------------------
    def _call_model(self, model: Any, messages: list[Any], retries: int = 2) -> AIMessage:
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return model.invoke(messages)
            except Exception as exc:  # transient API errors, rate limits
                last_error = exc
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        raise last_error  # type: ignore[misc]

    def _execute(self, name: str, args: dict, trace: Trace) -> str:
        """Run one tool with validation and error containment."""
        tool = self.tool_map.get(name)
        if tool is None:
            return json.dumps({"error": f"unknown tool '{name}'", "available": list(self.tool_map)})

        schema = getattr(tool, "args_schema", None)
        if schema is not None:
            try:
                schema.model_validate(args)
            except ValidationError as exc:
                errors = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())
                return json.dumps({"error": f"invalid arguments - {errors}"})
        try:
            observation = tool.invoke(args)
        except Exception as exc:
            return json.dumps({"error": f"{name} failed: {exc.__class__.__name__}: {exc}"})

        self._collect_sources(name, observation, trace)
        self._collect_state(name, observation)
        return observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False)

    def _collect_sources(self, name: str, observation: str, trace: Trace) -> None:
        if name != "search_course_material":
            return
        try:
            data = json.loads(observation)
        except Exception:
            return
        for p in data.get("passages", []):
            if p.get("source"):
                trace.note_source(f"{p['source']} p.{p.get('page', 0)}")

    def _collect_state(self, name: str, observation: str) -> None:
        """Remember what the student is working on, so follow-ups work."""
        if name != "make_study_plan":
            return
        try:
            data = json.loads(observation)
        except Exception:
            return
        if data.get("course"):
            self.memory.set("course", str(data["course"]))
        if data.get("topics"):
            self.memory.set("last_topics", " | ".join(data["topics"][:3]))
        if data.get("hours_per_day"):
            self.memory.set("hours_per_day", str(data["hours_per_day"]))

    def _step_hint(self) -> str:
        return f"You have at most {self.max_steps} tool steps for this goal."

    @staticmethod
    def _content(message: AIMessage) -> str:
        if isinstance(message.content, str):
            return message.content
        return json.dumps(message.content, ensure_ascii=False)

    @staticmethod
    def _short(text: str, limit: int = 400) -> str:
        flat = " ".join(str(text).split())
        return flat if len(flat) <= limit else flat[:limit] + "..."
