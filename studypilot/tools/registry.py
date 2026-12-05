"""One place that assembles the tool set the agent sees."""
from __future__ import annotations

from typing import Callable

from langchain_core.tools import BaseTool

from studypilot.config import Settings, settings as default_settings
from studypilot.rag.store import CourseIndex
from studypilot.tools.course_search import build_course_search_tool
from studypilot.tools.grade_calculator import build_grade_calculator_tool
from studypilot.tools.save_plan import build_save_plan_tool
from studypilot.tools.study_plan import build_study_plan_tool
from studypilot.tools.web_search import build_web_search_tool

Confirm = Callable[[str], bool]


def default_confirm(question: str) -> bool:
    answer = input(f"[confirm] {question} [y/N] ").strip().lower()
    return answer in {"y", "yes", "نعم", "اه", "أه"}


def build_tools(
    index: CourseIndex | None = None,
    confirm: Confirm | None = None,
    cfg: Settings | None = None,
    include_web: bool = True,
    mcp_tools: list[BaseTool] | None = None,
) -> list[BaseTool]:
    cfg = cfg or default_settings
    index = index or CourseIndex(cfg)
    if confirm is None:
        confirm = (lambda _q: True) if cfg.auto_confirm else default_confirm

    tools: list[BaseTool] = [
        build_course_search_tool(index),
        build_study_plan_tool(),
        build_grade_calculator_tool(),
        build_save_plan_tool(cfg.plans_dir, confirm),
    ]
    if include_web:
        tools.append(build_web_search_tool())
    if mcp_tools:
        tools.extend(mcp_tools)
    return tools
