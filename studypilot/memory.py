"""Short-term conversation memory.

Keeps the last N turns verbatim (a sliding window) plus a small key/value state
that survives across turns: the course the student is working on, the goal, the
last plan. This is what makes follow-up questions ("make it 5 days instead")
work without repeating the whole context.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class ConversationMemory:
    max_turns: int = 6
    turns: list[tuple[str, str]] = field(default_factory=list)
    state: dict[str, str] = field(default_factory=dict)

    # -- turns -------------------------------------------------------------
    def add_turn(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def as_messages(self) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        for question, answer in self.turns:
            messages.append(HumanMessage(content=question))
            messages.append(AIMessage(content=answer))
        return messages

    # -- state -------------------------------------------------------------
    def set(self, key: str, value: str) -> None:
        self.state[key] = value

    def get(self, key: str, default: str = "") -> str:
        return self.state.get(key, default)

    def state_block(self) -> str:
        if not self.state:
            return ""
        pairs = " || ".join(f"{k}={v}" for k, v in self.state.items())
        return f"Known student state: {pairs}."

    def clear(self) -> None:
        self.turns.clear()
        self.state.clear()
