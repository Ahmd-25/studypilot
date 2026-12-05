"""Custom tool 1: search_course_material (RAG retrieval)."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from studypilot.rag.store import CourseIndex, IndexNotBuilt
from studypilot.schemas import SearchInput

DESCRIPTION = (
    "Search the course material (lecture PDFs and problem sheets) and return the most "
    "relevant passages with their file name and page. Use this for any question about "
    "course content, definitions, formulas, exercises or exam topics. "
    "Input: query (what to look for) and k (how many passages, default 4)."
)


def build_course_search_tool(index: CourseIndex) -> StructuredTool:
    def _run(query: str, k: int = 4) -> str:
        try:
            result = index.search(query, k=k)
        except IndexNotBuilt as exc:
            return json.dumps({"error": str(exc), "passages": []}, ensure_ascii=False)
        except Exception as exc:  # never let a tool crash the agent
            return json.dumps(
                {"error": f"search failed: {exc.__class__.__name__}: {exc}", "passages": []},
                ensure_ascii=False,
            )
        if not result.passages:
            return json.dumps(
                {
                    "query": result.query,
                    "passages": [],
                    "message": "No passages matched. Try different keywords or a lecture name.",
                },
                ensure_ascii=False,
            )
        return json.dumps(result.model_dump(), ensure_ascii=False)

    return StructuredTool.from_function(
        func=_run,
        name="search_course_material",
        description=DESCRIPTION,
        args_schema=SearchInput,
    )
