"""Build the RAG index.

    python -m studypilot.rag.build_index            # build if empty
    python -m studypilot.rag.build_index --reset    # rebuild from scratch
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from studypilot.config import settings
from studypilot.rag.store import CourseIndex


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the StudyPilot course index")
    parser.add_argument("--kb", default=str(settings.kb_dir), help="knowledge base folder")
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the collection")
    args = parser.parse_args(argv)

    started = time.time()
    index = CourseIndex()
    stats = index.build(Path(args.kb), reset=args.reset)
    print("Index ready")
    print(f"  documents      : {stats.documents}")
    print(f"  pages          : {stats.pages}")
    print(f"  chunks         : {stats.chunks}")
    print(f"  chunk size     : {settings.chunk_size} chars, overlap {settings.chunk_overlap}")
    print(f"  embeddings     : {stats.embedding_model}")
    print(f"  collection     : {stats.collection}")
    print(f"  stored at      : {stats.path}")
    print(f"  took           : {time.time() - started:.1f}s")

    probe = index.search("what is the A* evaluation function", k=3)
    print("\nSanity check - 'what is the A* evaluation function'")
    for p in probe.passages:
        print(f"  {p.score:.3f}  {p.source} p.{p.page}  {p.text[:80]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
