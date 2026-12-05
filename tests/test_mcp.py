"""MCP server + client over stdio."""
import json

import pytest

from studypilot.mcp_server.client import MCPToolBridge


@pytest.fixture(scope="module")
def bridge():
    b = MCPToolBridge().start()
    yield b
    b.close()


def test_server_exposes_the_two_tools(bridge):
    assert set(bridge.tool_names()) == {"make_study_plan", "grade_calculator"}


def test_grade_tool_works_over_mcp(bridge):
    raw = bridge.call_tool(
        "grade_calculator",
        {
            "components": [
                {"name": "Midterm", "weight_percent": 30, "earned_percent": 80},
                {"name": "Final", "weight_percent": 70},
            ],
            "target_percent": 85,
        },
    )
    payload = json.loads(raw)
    assert payload["required_average_on_remaining"] == pytest.approx(87.14, abs=0.01)


def test_plan_tool_works_over_mcp(bridge):
    raw = bridge.call_tool(
        "make_study_plan", {"course": "IAS", "topics": ["Search"], "days": 2, "hours_per_day": 1}
    )
    payload = json.loads(raw)
    assert payload["days"] == 2
    assert payload["total_hours"] == 2.0


def test_langchain_wrappers_are_typed(bridge):
    tools = {t.name: t for t in bridge.as_langchain_tools()}
    assert "mcp_grade_calculator" in tools
    out = tools["mcp_make_study_plan"].invoke({"course": "IAS", "days": 1, "hours_per_day": 1})
    assert json.loads(out)["days"] == 1
