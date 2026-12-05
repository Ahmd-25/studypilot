"""Custom tool 3: grade_calculator."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from studypilot.schemas import GradeInput, GradeResult

DESCRIPTION = (
    "Compute the grade situation for a course. Pass the graded components with their "
    "weight in percent and the score you got (0-100); leave earned_percent empty for a "
    "component that is not graded yet. Also pass the target overall percent. "
    "Returns the current percent, the remaining weight and the average you need on the "
    "remaining work. All arithmetic is done here - do not compute it yourself."
)


def compute_grade(components: list[dict], target_percent: float) -> GradeResult:
    parsed = GradeInput.model_validate({"components": components, "target_percent": target_percent})
    total_weight = sum(c.weight_percent for c in parsed.components)
    if total_weight > 100.0001:
        raise ValueError(f"component weights add up to {total_weight:.1f}% which is more than 100%")

    graded = [c for c in parsed.components if c.earned_percent is not None]
    graded_weight = sum(c.weight_percent for c in graded)
    current = sum(c.weight_percent * float(c.earned_percent) / 100 for c in graded)
    remaining_weight = 100 - graded_weight

    required: float | None = None
    achievable = True
    if remaining_weight > 0.0001:
        required = (parsed.target_percent - current) / (remaining_weight / 100)
        achievable = required <= 100.0001
    else:
        achievable = current >= parsed.target_percent - 0.0001

    if remaining_weight <= 0.0001:
        explanation = (
            f"Everything is graded. Your final percent is {current:.2f}%, "
            f"{'so you reached' if achievable else 'so you missed'} the {parsed.target_percent:.0f}% target."
        )
    elif not graded:
        explanation = (
            f"Nothing is graded yet. To reach {parsed.target_percent:.0f}% overall you need "
            f"an average of {required:.1f}% on all {remaining_weight:.0f}% of the work."
        )
    elif required <= 0:
        explanation = (
            f"You already have {current:.2f}% from {graded_weight:.0f}% of the course, which is "
            f"enough for {parsed.target_percent:.0f}%. Anything above 0 on the remaining "
            f"{remaining_weight:.0f}% keeps you there."
        )
    elif achievable:
        explanation = (
            f"Current standing {current:.2f}% from {graded_weight:.0f}% graded. You need an "
            f"average of {required:.1f}% on the remaining {remaining_weight:.0f}% to reach "
            f"{parsed.target_percent:.0f}%."
        )
    else:
        explanation = (
            f"Current standing {current:.2f}% from {graded_weight:.0f}% graded. Reaching "
            f"{parsed.target_percent:.0f}% would need {required:.1f}% on the remaining "
            f"{remaining_weight:.0f}%, which is not possible. The highest reachable percent is "
            f"{current + remaining_weight:.2f}%."
        )

    return GradeResult(
        current_percent=round(current, 2),
        graded_weight=round(graded_weight, 2),
        remaining_weight=round(remaining_weight, 2),
        required_average_on_remaining=None if required is None else round(required, 2),
        achievable=achievable,
        explanation=explanation,
    )


def build_grade_calculator_tool() -> StructuredTool:
    def _run(components: list[dict], target_percent: float) -> str:
        try:
            result = compute_grade(components, target_percent)
        except Exception as exc:
            return json.dumps({"error": f"{exc.__class__.__name__}: {exc}"}, ensure_ascii=False)
        return json.dumps(result.model_dump(), ensure_ascii=False)

    return StructuredTool.from_function(
        func=_run,
        name="grade_calculator",
        description=DESCRIPTION,
        args_schema=GradeInput,
    )
