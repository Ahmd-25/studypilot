"""Prompt loading.

Prompts live in prompts/*.md as separate files (course requirement: never
hard-code prompts in the middle of the code) and are loaded through one place.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from studypilot.config import settings


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    path: Path = settings.prompts_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def system_prompt(state_block: str = "", extra: str = "") -> str:
    text = load_prompt("system_prompt.md")
    if state_block:
        text = f"{text}\n\n{state_block}"
    if extra:
        text = f"{text}\n\n{extra}"
    return text
