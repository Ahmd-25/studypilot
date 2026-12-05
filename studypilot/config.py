"""Central configuration.

Every tunable value comes from an environment variable (see .env.example) so
nothing secret or machine-specific is ever committed to the repository.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional but convenient for local runs
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the StudyPilot agent."""

    # ---- model -----------------------------------------------------------
    provider: str = os.getenv("LLM_PROVIDER", "auto")
    model: str = os.getenv("LLM_MODEL", "")
    temperature: float = _env_float("LLM_TEMPERATURE", 0.0)
    base_url: str | None = os.getenv("LLM_BASE_URL") or None

    # ---- agent -----------------------------------------------------------
    max_steps: int = _env_int("AGENT_MAX_STEPS", 8)
    memory_turns: int = _env_int("MEMORY_TURNS", 6)
    auto_confirm: bool = os.getenv("AUTO_CONFIRM", "0") == "1"

    # ---- RAG -------------------------------------------------------------
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "auto")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chunk_size: int = _env_int("CHUNK_SIZE", 800)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 100)
    top_k: int = _env_int("RETRIEVAL_K", 4)

    # ---- paths -----------------------------------------------------------
    root: Path = ROOT
    kb_dir: Path = ROOT / "knowledge_base"
    prompts_dir: Path = ROOT / "prompts"
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", str(ROOT / "chroma_db")))
    collection: str = os.getenv("CHROMA_COLLECTION", "course_material")
    runs_dir: Path = ROOT / "runs"
    plans_dir: Path = ROOT / "saved_plans"


settings = Settings()
