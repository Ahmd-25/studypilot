"""Custom tool 4: save_study_plan - the only tool with a side effect.

Side-effect tools need a safety check, so every call goes through a confirmation
function. In the terminal it asks the student; in demo/CI mode AUTO_CONFIRM=1
answers automatically and the trace records that the write was pre-approved.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from langchain_core.tools import StructuredTool

from studypilot.schemas import SavePlanInput, SavePlanResult

DESCRIPTION = (
    "Save the finished study plan to a text file in the saved_plans folder. "
    "Only call this after the student agreed to save it. "
    "Input: filename (e.g. 'ias_plan.txt') and plan_text (the full plan)."
)

Confirm = Callable[[str], bool]


def _safe_name(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._\u0600-\u06FF-]", "_", name)
    if not name.endswith((".txt", ".md")):
        name += ".txt"
    return name


def save_plan(plans_dir: Path, filename: str, plan_text: str, confirm: Confirm) -> SavePlanResult:
    payload = SavePlanInput(filename=filename, plan_text=plan_text)
    target = plans_dir / _safe_name(payload.filename)

    if not confirm(f"Save the plan to {target.name}?"):
        return SavePlanResult(saved=False, message="The student did not confirm, so nothing was written.")

    plans_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(payload.plan_text, encoding="utf-8")
    return SavePlanResult(
        saved=True,
        path=str(target),
        bytes_written=len(payload.plan_text.encode("utf-8")),
        message=f"Saved to {target}",
    )


def build_save_plan_tool(plans_dir: Path, confirm: Confirm) -> StructuredTool:
    def _run(filename: str, plan_text: str) -> str:
        try:
            result = save_plan(plans_dir, filename, plan_text, confirm)
        except Exception as exc:
            return json.dumps({"saved": False, "error": f"{exc.__class__.__name__}: {exc}"})
        return json.dumps(result.model_dump(), ensure_ascii=False)

    return StructuredTool.from_function(
        func=_run,
        name="save_study_plan",
        description=DESCRIPTION,
        args_schema=SavePlanInput,
    )
