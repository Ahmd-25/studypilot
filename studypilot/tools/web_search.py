"""Ready-made LangChain tool (not written by the team): public web search.

Kept separate from the course material on purpose - course facts must come from
RAG, never from the open web.
"""
from __future__ import annotations

from langchain_core.tools import StructuredTool

DESCRIPTION = (
    "Search the public web for general information that is not in the course material "
    "(for example a definition from another source, or a public study resource). "
    "Never use this for course content."
)


def build_web_search_tool() -> StructuredTool:
    def _run(query: str) -> str:
        try:
            from langchain_community.tools import DuckDuckGoSearchRun

            result = DuckDuckGoSearchRun().run(query)
            return str(result)[:1500] or "No results."
        except Exception as exc:
            return (
                f"web_search is unavailable right now ({exc.__class__.__name__}). "
                "Continue with the course material only and tell the student the web search failed."
            )

    return StructuredTool.from_function(
        func=_run,
        name="web_search",
        description=DESCRIPTION,
    )
