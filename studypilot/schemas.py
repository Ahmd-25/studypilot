"""Pydantic schemas.

Two jobs:
  * tool input schemas  -> the typed contract the model sees and LangChain validates
  * tool output models  -> validated, predictable results instead of raw dicts
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
class SearchInput(BaseModel):
    query: str = Field(..., min_length=2, description="What to look for in the course material.")
    k: int = Field(4, ge=1, le=10, description="How many chunks to return (default 4).")


class Passage(BaseModel):
    text: str
    source: str = Field(..., description="File name, e.g. IAS_Lec4.pdf")
    title: str = Field("", description="Document title taken from the file's first page")
    page: int = 0
    chunk: int = 0
    score: float = 0.0


class SearchResult(BaseModel):
    query: str
    passages: list[Passage]
    message: str = ""
    keyword_fallback: bool = False


# --------------------------------------------------------------------------
# Study plan
# --------------------------------------------------------------------------
class PlanBlock(BaseModel):
    topic: str
    minutes: int = Field(..., gt=0)
    activity: Literal[
        "read", "practice", "recall", "review", "self-test", "break"
    ] = "read"
    detail: str = ""


class PlanDay(BaseModel):
    day: int
    date: str
    blocks: list[PlanBlock]
    total_minutes: int


class StudyPlan(BaseModel):
    course: str
    days: int = Field(..., ge=1, le=30)
    hours_per_day: float = Field(..., gt=0, le=12)
    total_hours: float
    topics: list[str]
    schedule: list[PlanDay]
    notes: str = ""

    def as_text(self) -> str:
        lines = [
            f"Study plan - {self.course}",
            f"{self.days} day(s), {self.hours_per_day}h/day, {self.total_hours}h total",
            "",
        ]
        for day in self.schedule:
            lines.append(f"Day {day.day} ({day.date}) - {day.total_minutes} min")
            for b in day.blocks:
                lines.append(f"  - {b.topic} | {b.activity} | {b.minutes} min | {b.detail}")
            lines.append("")
        if self.notes:
            lines.append(self.notes)
        return "\n".join(lines).strip()


class PlanInput(BaseModel):
    course: str = Field(..., min_length=1, description="Course name, e.g. 'Intelligent Autonomous Systems'.")
    topics: list[str] = Field(
        default_factory=list,
        description="Topics to cover, in priority order. Leave empty to plan a general revision.",
    )
    days: int = Field(..., ge=1, le=30, description="Days available before the deadline.")
    hours_per_day: float = Field(2.0, gt=0, le=12, description="Study hours available per day.")
    start_date: str | None = Field(
        None, description="ISO date (YYYY-MM-DD) of day 1. Defaults to today."
    )

    @field_validator("topics")
    @classmethod
    def _strip_topics(cls, v: list[str]) -> list[str]:
        return [t.strip() for t in v if t and t.strip()]


# --------------------------------------------------------------------------
# Grades
# --------------------------------------------------------------------------
class Component(BaseModel):
    name: str = Field(..., description="e.g. 'Midterm', 'Quiz 1', 'Final'")
    weight_percent: float = Field(..., ge=0, le=100)
    earned_percent: float | None = Field(
        None, ge=0, le=100, description="Score on this component (0-100). Omit if not graded yet."
    )


class GradeInput(BaseModel):
    components: list[Component] = Field(..., min_length=1)
    target_percent: float = Field(..., ge=0, le=100, description="Overall course grade you want (0-100).")


class GradeResult(BaseModel):
    current_percent: float
    graded_weight: float
    remaining_weight: float
    required_average_on_remaining: float | None
    achievable: bool
    explanation: str


# --------------------------------------------------------------------------
# Side-effect tool
# --------------------------------------------------------------------------
class SavePlanInput(BaseModel):
    filename: str = Field(..., min_length=3, description="File name, e.g. 'ias_plan.txt'.")
    plan_text: str = Field(..., min_length=10, description="Full plan text to save.")


class SavePlanResult(BaseModel):
    saved: bool
    path: str = ""
    bytes_written: int = 0
    message: str = ""


# --------------------------------------------------------------------------
# Agent lifecycle
# --------------------------------------------------------------------------
Phase = Literal["PERCEIVE", "PLAN", "ACT", "OBSERVE", "MEMORY", "STOP"]


class AgentStep(BaseModel):
    step: int
    phase: Phase
    title: str
    detail: str = ""
    ts: str = ""


class AgentResult(BaseModel):
    goal: str
    answer: str
    steps: list[AgentStep]
    stop_reason: str
    tool_calls: int
    sources: list[str]
    elapsed_s: float


class ReviewSummary(BaseModel):
    """Structured output produced at the end of a run (Pydantic structured output)."""

    goal_understood: str
    tools_used: list[str]
    sources: list[str]
    answer_summary: str
    next_steps: list[str]
