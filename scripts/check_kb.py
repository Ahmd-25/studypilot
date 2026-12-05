"""Print the knowledge base statistics used in the report.

    python scripts/check_kb.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studypilot.config import settings  # noqa: E402
from studypilot.rag.loader import chunk_documents, load_documents  # noqa: E402


def main() -> int:
    docs = load_documents(settings.kb_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    files = sorted({d.source for d in docs})
    print(f"documents : {len(files)}")
    print(f"pages     : {len(docs)}")
    print(f"characters: {sum(len(d.text) for d in docs):,}")
    print(f"chunks    : {len(chunks)} (size {settings.chunk_size}, overlap {settings.chunk_overlap})")
    print(f"avg chunk : {sum(len(c.text) for c in chunks) // len(chunks)} chars")
    print("\nfiles:")
    for f in files:
        pages = sum(1 for d in docs if d.source == f)
        print(f"  {f:<52} {pages:>3} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
