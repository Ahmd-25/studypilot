"""StudyPilot command line.

    python main.py --build-index        # one-time RAG index build
    python main.py                      # interactive chat (keeps memory)
    python main.py --ask "..."          # one goal, then exit
    python main.py --demo               # four scripted scenarios, offline
"""
from __future__ import annotations

import argparse
import sys

from studypilot.agent import StudyPilotAgent
from studypilot.config import settings
from studypilot.llm import build_llm, describe_llm
from studypilot.memory import ConversationMemory
from studypilot.rag.store import CourseIndex
from studypilot.tools.registry import build_tools, default_confirm

DEMO_GOALS = [
    "Help me prepare for the Intelligent Autonomous Systems quiz in 3 days, I can study 2 hours a day.",
    "What is the A* evaluation function and what does the heuristic do?",
    "I have midterm 30% 80, quiz 20% 90, final 50% left. Target 85.",
    "Make the plan 5 days instead.",
]


def make_agent(use_mcp: bool = False, auto_confirm: bool = False) -> StudyPilotAgent:
    index = CourseIndex()
    tools = build_tools(
        index=index,
        confirm=(lambda _q: True) if auto_confirm else default_confirm,
    )
    bridge = None
    if use_mcp:
        from studypilot.mcp_server.client import MCPToolBridge

        bridge = MCPToolBridge().start()
        tools.extend(bridge.as_langchain_tools())
        print(f"MCP tools attached: {[t.name for t in bridge.as_langchain_tools()]}")
    agent = StudyPilotAgent(build_llm(), tools, memory=ConversationMemory(settings.memory_turns))
    agent._mcp_bridge = bridge  # keep the session alive for the process lifetime
    return agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StudyPilot - study assistant agent")
    parser.add_argument("--ask", help="one goal, then exit")
    parser.add_argument("--demo", action="store_true", help="run the offline demo scenarios")
    parser.add_argument("--build-index", action="store_true", help="build the RAG index and exit")
    parser.add_argument("--use-mcp", action="store_true", help="also attach the MCP server tools")
    parser.add_argument("--auto-confirm", action="store_true", help="approve side-effect tools without asking")
    args = parser.parse_args(argv)

    if args.build_index:
        from studypilot.rag.build_index import main as build_main

        return build_main([])

    if args.demo:
        agent = make_agent(args.use_mcp, auto_confirm=True)
        print(f"model: {describe_llm()}\n")
        for i, goal in enumerate(DEMO_GOALS, 1):
            print(f"\n### scenario {i}: {goal}")
            result = agent.run(goal)
            print(f"\nANSWER:\n{result.answer}\n")
            path = agent.last_trace.save(settings.runs_dir, f"demo{i}")
            print(f"trace saved: {path}\n" + "-" * 74)
        return 0

    if args.ask:
        agent = make_agent(args.use_mcp, auto_confirm=args.auto_confirm)
        result = agent.run(args.ask)
        print(f"\nANSWER:\n{result.answer}")
        print(f"\nstop reason: {result.stop_reason} | tool calls: {result.tool_calls} | {result.elapsed_s}s")
        return 0

    # interactive
    agent = make_agent(args.use_mcp, auto_confirm=args.auto_confirm)
    print(f"StudyPilot ready ({describe_llm()}). Type 'exit' to quit.")
    while True:
        try:
            goal = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if goal.lower() in {"exit", "quit", "خروج"}:
            break
        if not goal:
            continue
        result = agent.run(goal)
        print(f"\n{result.answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
