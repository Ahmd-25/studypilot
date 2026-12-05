"""Custom tool 2: make_study_plan.

Pure function, no I/O: turns topics + available time into a day-by-day schedule.
Kept side-effect free so the MCP server can expose it unchanged.
"""
from __future__ import annotations

from datetime import date, timedelta

from langchain_core.tools import StructuredTool

from studypilot.schemas import PlanBlock, PlanDay, PlanInput, StudyPlan

DESCRIPTION = (
    "Build a day-by-day study plan. Give the course, the topics to cover (in priority "
    "order), how many days are left and how many hours per day are available. "
    "Returns a schedule with blocks, minutes and activities, plus the total hours. "
    "This tool does the time arithmetic - do not compute the schedule yourself."
)

ACTIVITY_CYCLE = ["read", "practice", "recall"]


def build_plan(
    course: str,
    topics: list[str],
    days: int,
    hours_per_day: float,
    start_date: str | None = None,
) -> StudyPlan:
    topics = [t.strip() for t in topics if t and t.strip()] or ["General revision"]
    per_day = int(round(hours_per_day * 60))
    day_one = date.fromisoformat(start_date) if start_date else date.today()

    schedule: list[PlanDay] = []
    block_count = max(1, -(-per_day // 50))   # ceil, so a block never exceeds ~50 min
    base_len = per_day // block_count
    remainder = per_day - base_len * block_count

    for d in range(days):
        blocks: list[PlanBlock] = []
        for b in range(block_count):
            minutes = base_len + (remainder if b == block_count - 1 else 0)
            topic = topics[(d * block_count + b) % len(topics)]
            activity = ACTIVITY_CYCLE[(d + b) % len(ACTIVITY_CYCLE)]
            detail = ""
            if b == block_count - 1:
                activity = "review"
                detail = "Close the day with active recall of everything above."
            if d == days - 1 and b == block_count - 1:
                activity = "self-test"
                detail = "Answer past questions under exam conditions, no notes."
            if b == 0 and d > 0:
                detail = "Start with 10 minutes of recall on yesterday's topics."
            blocks.append(
                PlanBlock(topic=topic, minutes=minutes, activity=activity, detail=detail)  # type: ignore[arg-type]
            )
        schedule.append(
            PlanDay(
                day=d + 1,
                date=(day_one + timedelta(days=d)).isoformat(),
                blocks=blocks,
                total_minutes=sum(b.minutes for b in blocks),
            )
        )

    plan = StudyPlan(
        course=course,
        days=days,
        hours_per_day=hours_per_day,
        total_hours=round(days * hours_per_day, 2),
        topics=topics,
        schedule=schedule,
        notes=(
            "Rule of thumb: read the lecture, then solve the sheet for it the same day, "
            "then recall it out loud the next morning. Revisit the weakest topic on the last day."
        ),
    )
    return plan


def build_study_plan_tool() -> StructuredTool:
    def _run(
        course: str,
        topics: list[str] | None = None,
        days: int = 3,
        hours_per_day: float = 2.0,
        start_date: str | None = None,
    ) -> str:
        try:
            plan = build_plan(course, list(topics or []), days, hours_per_day, start_date)
        except Exception as exc:
            return f'{{"error": "could not build plan: {exc.__class__.__name__}: {exc}"}}'
        payload = plan.model_dump()
        payload["plan_text"] = plan.as_text()
        import json

        return json.dumps(payload, ensure_ascii=False)

    return StructuredTool.from_function(
        func=_run,
        name="make_study_plan",
        description=DESCRIPTION,
        args_schema=PlanInput,
    )
