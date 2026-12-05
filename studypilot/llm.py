"""Model access.

Any provider works. Hosted OpenAI-compatible APIs (OpenAI, Groq, OpenRouter,
Together, local Ollama) share one code path through ``ChatOpenAI`` + ``base_url``.

There is also a deterministic ``fake`` provider (``ScriptedChatModel``). It needs
no API key and always produces the same tool calls, so the agent loop, the tests
and the evaluation harness can run offline and in CI. It is a test double, not a
language model: real answers need a real provider.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from studypilot.config import Settings, settings as default_settings

PROVIDER_DEFAULTS = {
    "openai": ("gpt-4o-mini", None, "OPENAI_API_KEY"),
    "groq": ("llama-3.3-70b-versatile", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("openai/gpt-4o-mini", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ("meta-llama/Llama-3.3-70B-Instruct-Turbo", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "ollama": ("llama3.1", "http://localhost:11434/v1", None),
}


def resolve_provider(cfg: Settings) -> str:
    provider = (cfg.provider or "auto").lower()
    if provider == "auto":
        return "openai" if os.getenv("OPENAI_API_KEY") else "fake"
    return provider


def build_llm(cfg: Settings | None = None) -> BaseChatModel:
    cfg = cfg or default_settings
    provider = resolve_provider(cfg)

    if provider == "fake":
        return ScriptedChatModel(max_steps=cfg.max_steps)

    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Use one of: "
            f"{', '.join(sorted(PROVIDER_DEFAULTS))}, fake, auto."
        )

    from langchain_openai import ChatOpenAI  # lazy: fake runs need no key

    default_model, default_base, key_env = PROVIDER_DEFAULTS[provider]
    api_key = os.getenv(key_env, "") if key_env else "ollama"
    if key_env and not api_key:
        raise RuntimeError(
            f"LLM_PROVIDER={provider} needs {key_env}. Put it in .env (never in the repo)."
        )
    return ChatOpenAI(
        model=cfg.model or default_model,
        temperature=cfg.temperature,
        base_url=cfg.base_url or default_base,
        api_key=api_key,
    )


def describe_llm(cfg: Settings | None = None) -> str:
    cfg = cfg or default_settings
    provider = resolve_provider(cfg)
    if provider == "fake":
        return "fake (offline scripted model - no API key needed)"
    model = cfg.model or PROVIDER_DEFAULTS[provider][0]
    return f"{provider}:{model}"


# ---------------------------------------------------------------------------
# Offline scripted model (test double)
# ---------------------------------------------------------------------------
PLAN_WORDS = ("plan", "schedule", "prepare", "revise", "study", "خطة", "خطه", "ذاكر", "مذاكرة", "استعد")
GRADE_WORDS = ("grade", "mark", "percent", "score", "target", "درجة", "درجات", "نسبة", "علامة")
SAVE_WORDS = ("save", "file", "احفظ", "ملف")


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    """Whole-word match, so 'motion planning' does not count as 'plan'."""
    for w in words:
        if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text):
            return True
    return False


def _last_human(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _tool_history(messages: Sequence[BaseMessage]) -> list[tuple[str, str]]:
    return [(m.name or "", str(m.content)) for m in messages if isinstance(m, ToolMessage)]


def _state_from(messages: Sequence[BaseMessage]) -> dict[str, str]:
    """Read the 'Known student state: a=b; c=d' line the agent puts in the system prompt."""
    for m in messages:
        text = str(m.content)
        if "Known student state:" not in text:
            continue
        tail = text.split("Known student state:", 1)[1]
        state = {}
        for part in tail.split("||"):
            if "=" in part:
                key, value = part.split("=", 1)
                state[key.strip().strip(".")] = value.strip().strip(".")
        return state
    return {}


def _numbers(pattern: str, text: str, default: float) -> float:
    m = re.search(pattern, text, re.I)
    return float(m.group(1)) if m else default


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for a tool-calling chat model.

    It reads the goal, checks which tools already ran, and emits the next
    sensible tool call - exactly the message shape a real model returns, so the
    rest of the system cannot tell the difference.
    """

    max_steps: int = 8
    _tool_names: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "studypilot-scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":  # type: ignore[override]
        names = []
        for t in tools:
            names.append(getattr(t, "name", None) or getattr(t, "__name__", ""))
        self._tool_names = [n for n in names if n]
        return self

    # -- helpers -----------------------------------------------------------
    def _call(self, name: str, args: dict) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])

    def _topics_from_search(self, content: str) -> list[str]:
        try:
            data = json.loads(content)
        except Exception:
            return []
        topics, seen = [], set()
        for p in data.get("passages", []):
            title = (p.get("title") or p.get("source") or "").strip()
            title = re.sub(
                r"^(INTELLIGENT AUTONOMOUS SYSTEMS|Intelligent Autonomous Systems)\s*",
                "",
                title,
                flags=re.I,
            )
            title = re.sub(r"^Lecture\s*\d+\s*[:\-—]?\s*", "", title, flags=re.I).strip(" :-—")
            key = title.lower()[:40]
            if title and key not in seen:
                seen.add(key)
                topics.append(title[:70])
        return topics[:4]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        goal = _last_human(messages)
        lower = goal.lower()
        history = _tool_history(messages)
        called = [name for name, _ in history]
        has = lambda n: n in called  # noqa: E731

        # ---- intent routing ---------------------------------------------
        if _has_word(lower, GRADE_WORDS) and "grade_calculator" in self._tool_names:
            if not has("grade_calculator"):
                comps = []
                for m in re.finditer(
                    r"([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF ]{2,20}?)\s*(\d{1,3})\s*%\s*(?:[=:]?\s*(\d{1,3}))?",
                    goal,
                ):
                    name = m.group(1).strip(" ,.-")
                    name = re.sub(r"^(i|and|with|target|my)\s+", "", name, flags=re.I).strip()
                    if not name or name.lower() in {"target", "goal"}:
                        continue
                    comps.append(
                        {
                            "name": name,
                            "weight_percent": float(m.group(2)),
                            "earned_percent": float(m.group(3)) if m.group(3) else None,
                        }
                    )
                if comps:
                    target = _numbers(r"target\s*(\d{1,3})", goal, 85.0)
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=self._call(
                                    "grade_calculator",
                                    {"components": comps, "target_percent": target},
                                )
                            )
                        ]
                    )
            else:
                result = history[-1][1]
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=f"Grade check:\n{result}"))]
                )

        if _has_word(lower, PLAN_WORDS) and "make_study_plan" in self._tool_names:
            state = _state_from(messages)
            search_content = next((c for n, c in history if n == "search_course_material"), "")

            if not has("make_study_plan"):
                remembered = [t.strip() for t in state.get("last_topics", "").split("|") if t.strip()]
                days = int(_numbers(r"(\d+)\s*(?:day|days|أيام|يوم)", goal, 3))
                hours = _numbers(
                    r"(\d+(?:\.\d+)?)\s*(?:h|hour|hours|ساعة|ساعات)",
                    goal,
                    float(state.get("hours_per_day", 2.0) or 2.0),
                )
                # A follow-up like "make it 5 days instead" reuses the topics we
                # already planned for - that is the short-term memory at work.
                if remembered and not search_content:
                    topics = remembered
                elif search_content:
                    topics = self._topics_from_search(search_content) or ["General revision"]
                else:
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=self._call(
                                    "search_course_material", {"query": goal, "k": 4}
                                )
                            )
                        ]
                    )
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=self._call(
                                "make_study_plan",
                                {
                                    "course": state.get("course", "Intelligent Autonomous Systems"),
                                    "topics": topics,
                                    "days": days,
                                    "hours_per_day": hours,
                                },
                            )
                        )
                    ]
                )

            plan_content = next(c for n, c in history if n == "make_study_plan")
            plan_text, sources = plan_content, []
            try:
                plan_text = json.loads(plan_content).get("plan_text") or plan_content
            except Exception:
                pass
            if search_content:
                try:
                    sources = [p.get("source", "") for p in json.loads(search_content).get("passages", [])]
                except Exception:
                    sources = []
            cited = ", ".join(dict.fromkeys(s for s in sources if s))
            tail = f"Sources used: {cited}.\n" if cited else ""
            answer = (
                f"{plan_text}\n\n"
                f"{tail}"
                "Say the word and I will save it as a file, or change the days/hours."
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

        # ---- default: retrieval question --------------------------------
        if "search_course_material" in self._tool_names and not has("search_course_material"):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=self._call("search_course_material", {"query": goal, "k": 4})
                    )
                ]
            )
        if has("search_course_material"):
            content = [c for n, c in history if n == "search_course_material"][-1]
            try:
                data = json.loads(content)
                passages = data.get("passages", [])
            except Exception:
                passages = []
            if not passages:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="I could not find that in the course material. "
                                "Try naming the lecture or the concept differently."
                            )
                        )
                    ]
                )
            first = passages[0]
            snippet = " ".join(first["text"].split())[:420]
            cites = ", ".join(f"({p['source']} p.{p['page']})" for p in passages[:3])
            answer = f"From the course material: {snippet}...\n\nSources: {cites}"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="I need the course material index before I can answer. "
                        "Run: python -m studypilot.rag.build_index"
                    )
                )
            ]
        )
