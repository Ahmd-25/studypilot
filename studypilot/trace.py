"""Visible agent lifecycle.

Every run records one event per lifecycle phase so the trace can be printed in
the terminal, saved as JSONL and pasted into the report:

    PERCEIVE -> PLAN -> ACT -> OBSERVE -> MEMORY -> STOP
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from studypilot.schemas import AgentStep


@dataclass
class Trace:
    events: list[AgentStep] = field(default_factory=list)
    tool_calls: int = 0
    sources: list[str] = field(default_factory=list)

    def add(self, step: int, phase: str, title: str, detail: str = "") -> AgentStep:
        event = AgentStep(
            step=step,
            phase=phase,  # type: ignore[arg-type]
            title=title,
            detail=detail,
            ts=datetime.now().isoformat(timespec="seconds"),
        )
        self.events.append(event)
        return event

    def note_source(self, source: str) -> None:
        if source and source not in self.sources:
            self.sources.append(source)

    # -- output ------------------------------------------------------------
    def pretty(self) -> str:
        width = 74
        lines = ["=" * width, " AGENT TRACE", "=" * width]
        for e in self.events:
            lines.append(f"[{e.step:02d}] {e.phase:<9} {e.title}")
            if e.detail:
                for chunk in str(e.detail).splitlines():
                    lines.append(f"            {chunk}")
        lines.append("-" * width)
        lines.append(f" tool calls: {self.tool_calls} | sources: {len(self.sources)}")
        lines.append("=" * width)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "events": [e.model_dump() for e in self.events],
            "tool_calls": self.tool_calls,
            "sources": self.sources,
        }

    def save(self, runs_dir: Path, tag: str = "run") -> Path:
        runs_dir.mkdir(parents=True, exist_ok=True)
        path = runs_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{tag}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
