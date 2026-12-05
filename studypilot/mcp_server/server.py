"""MCP server exposing two of the StudyPilot tools.

Transport: stdio (the server is launched as a subprocess by the client).
Start it manually for a smoke test:

    python -m studypilot.mcp_server.server

Tools exposed: make_study_plan, grade_calculator.
Resource: studypilot://knowledge-base (the list of indexed documents).
"""
from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from studypilot.config import settings
from studypilot.tools.grade_calculator import compute_grade
from studypilot.tools.study_plan import build_plan

mcp = FastMCP("studypilot-tools")


@mcp.tool()
def make_study_plan(
    course: str,
    topics: list[str] | None = None,
    days: int = 3,
    hours_per_day: float = 2.0,
    start_date: str | None = None,
) -> dict:
    """Build a day-by-day study plan and return the schedule plus a text version."""
    plan = build_plan(course, list(topics or []), days, hours_per_day, start_date)
    payload = plan.model_dump()
    payload["plan_text"] = plan.as_text()
    return payload


@mcp.tool()
def grade_calculator(components: list[dict], target_percent: float) -> dict:
    """Work out the average needed on the remaining work to reach a target percent.

    components: list of {name, weight_percent, earned_percent?}
    """
    return compute_grade(components, target_percent).model_dump()


@mcp.resource("studypilot://knowledge-base")
def knowledge_base() -> str:
    """The documents the RAG index was built from."""
    files = sorted(p.name for p in Path(settings.kb_dir).rglob("*") if p.suffix.lower() in {".pdf", ".md", ".txt"})
    return json.dumps({"documents": files, "count": len(files)}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
