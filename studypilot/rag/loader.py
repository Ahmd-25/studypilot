"""Loading, cleaning and chunking the knowledge base.

The pipeline is deliberately explicit because the report has to justify every
choice: load -> clean -> chunk (800 chars, 100 overlap) -> embed -> store.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".txt"}


@dataclass
class Document:
    text: str
    source: str          # file name
    page: int            # 1-based page number (0 for text files)
    title: str           # human readable document title


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    title: str
    index: int           # chunk index inside the document


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # join hyphenated line breaks
    text = re.sub(r"[ \t\u00a0]+", " ", text)         # collapse runs of spaces
    text = re.sub(r"\n{2,}", "\n", text)              # collapse blank lines
    text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.M)  # bare page numbers
    text = re.sub(r"\s+", " ", text)                  # slides are one blob anyway
    return text.strip()


def _title_from(text: str, fallback: str) -> str:
    head = " ".join(text.split())[:220]
    head = re.sub(r"^(INTELLIGENT AUTONOMOUS SYSTEMS|Intelligent Autonomous Systems)\s*", "", head, flags=re.I)
    head = re.split(r"(Lecture materials|Learning Objectives|Learning objectives|•)", head)[0]
    head = re.sub(r"\s+", " ", head).strip(" :-—")
    if not head:
        return fallback
    if len(head) > 68:                     # cut on a word boundary
        head = head[:68].rsplit(" ", 1)[0]
    return head.strip(" :-—,") or fallback


def _read_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs: list[Document] = []
    title = ""
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        text = _clean(raw)
        if len(text) < 40:            # image-only page: nothing to index
            continue
        if not title:
            title = _title_from(text, path.stem)
        docs.append(Document(text=text, source=path.name, page=i, title=title))
    return docs


def _read_text(path: Path) -> list[Document]:
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    if not text:
        return []
    first_line = text.split("\n")[0][:80]
    return [Document(text=text, source=path.name, page=0, title=first_line or path.stem)]


def load_documents(kb_dir: Path) -> list[Document]:
    docs: list[Document] = []
    files = sorted(p for p in kb_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
    for path in files:
        docs.extend(_read_pdf(path) if path.suffix.lower() == ".pdf" else _read_text(path))
    return docs


def chunk_documents(
    docs: list[Document], size: int = 800, overlap: int = 100
) -> list[Chunk]:
    """Character chunks of ``size`` with ``overlap``, cut at sentence boundaries."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for doc in docs:
        text = doc.text
        start, index = 0, 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                window = text[start:end]
                cut = max(window.rfind(". "), window.rfind("؟ "), window.rfind("; "))
                if cut > size * 0.55:
                    end = start + cut + 1
            piece = text[start:end].strip()
            if len(piece) > 60:
                chunks.append(
                    Chunk(text=piece, source=doc.source, page=doc.page, title=doc.title, index=index)
                )
                index += 1
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks
