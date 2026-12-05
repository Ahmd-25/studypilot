"""Evaluation harness.

    python eval/run_eval.py            # runs the 15 tasks with the configured provider
    python eval/run_eval.py --write    # also rewrites docs/evaluation.md

Scoring per task:
  tool_choice - every expected tool appears in the trace
  grounding   - answers that should cite course material do cite a file + page
  shape       - plan tasks return a plan, grade tasks return grade numbers
  stop        - the run ended with a final answer inside the step limit
"""
from __future__ import annotations

import argparse
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studypilot.agent import StudyPilotAgent  # noqa: E402
from studypilot.llm import build_llm, describe_llm  # noqa: E402
from studypilot.memory import ConversationMemory  # noqa: E402
from studypilot.rag.store import CourseIndex  # noqa: E402
from studypilot.tools.registry import build_tools  # noqa: E402


def score(task: dict, result) -> dict:
    called = [e.title.split("(")[0] for e in result.steps if e.phase == "ACT"]
    tool_ok = all(t in called for t in task["expected_tools"])
    answer = result.answer or ""
    expects = task.get("expects", "")
    grounding = True
    if expects == "source":
        grounding = (".pdf" in answer and "p." in answer) or bool(result.sources)
    shape = True
    if expects == "plan":
        shape = "Study plan" in answer and "Day 1" in answer
    if expects == "grade":
        shape = "current_percent" in answer or "%" in answer
    stop_ok = result.stop_reason == "final_answer"
    return {
        "id": task["id"],
        "tool_choice": tool_ok,
        "grounding": grounding,
        "shape": shape,
        "stop": stop_ok,
        "tools": ", ".join(dict.fromkeys(called)),
        "steps": result.tool_calls,
        "answer": " ".join(answer.split())[:120],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write docs/evaluation.md")
    args = parser.parse_args(argv)

    tasks = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    index = CourseIndex()
    tools = build_tools(index=index, confirm=lambda _q: True)

    rows = []
    for task in tasks:
        agent = StudyPilotAgent(build_llm(), tools, memory=ConversationMemory())
        result = agent.run(task["question"], verbose=False)
        rows.append(score(task, result))

    def rate(key: str) -> float:
        return 100.0 * sum(1 for r in rows if r[key]) / len(rows)

    summary = {k: rate(k) for k in ("tool_choice", "grounding", "shape", "stop")}
    print(f"provider: {describe_llm()} | tasks: {len(rows)}")
    for k, v in summary.items():
        print(f"  {k:<12} {v:5.1f}%")
    print(f"  avg tool steps {statistics.mean(r['steps'] for r in rows):.2f}")

    if args.write:
        lines = [
            "# Evaluation",
            "",
            f"Provider: `{describe_llm()}` | tasks: {len(rows)} | run {datetime.now():%Y-%m-%d %H:%M}",
            "",
            "| # | Task | Tools called | Tool choice | Grounded | Shape | Stopped |",
            "|---|------|--------------|:-----------:|:--------:|:-----:|:-------:|",
        ]
        for task, r in zip(tasks, rows):
            q = task["question"].replace("|", "/")
            lines.append(
                f"| {r['id']} | {q} | `{r['tools']}` | {'PASS' if r['tool_choice'] else 'FAIL'} "
                f"| {'PASS' if r['grounding'] else 'FAIL'} | {'PASS' if r['shape'] else 'FAIL'} "
                f"| {'PASS' if r['stop'] else 'FAIL'} |"
            )
        lines += [
            "",
            "## Scores",
            "",
            "| Metric | Score |",
            "|--------|-------|",
            *[f"| {k} | {v:.0f}% |" for k, v in summary.items()],
            f"| average tool steps | {statistics.mean(r['steps'] for r in rows):.2f} |",
            "",
        ]
        (ROOT / "docs" / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")
        print("wrote docs/evaluation.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
