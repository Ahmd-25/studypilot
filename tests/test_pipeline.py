"""RAG pipeline: loading, cleaning, chunking, indexing, retrieval."""
from pathlib import Path

import pytest

from studypilot.config import Settings
from studypilot.rag.loader import chunk_documents, load_documents
from studypilot.rag.store import CourseIndex, IndexNotBuilt

KB = Path(__file__).resolve().parent.parent / "knowledge_base"


def test_knowledge_base_has_at_least_10_documents():
    files = [p for p in KB.rglob("*") if p.suffix.lower() == ".pdf"]
    assert len(files) >= 10


def test_loader_extracts_text_and_titles():
    docs = load_documents(KB)
    assert len(docs) > 100
    assert all(len(d.text) > 40 for d in docs)
    assert all(d.title for d in docs)
    assert {d.source for d in docs} >= {"IAS_Lec1.pdf", "IAS_Lec4.pdf"}


def test_chunks_respect_size_and_overlap():
    docs = load_documents(KB)[:20]
    chunks = chunk_documents(docs, size=800, overlap=100)
    assert chunks
    assert max(len(c.text) for c in chunks) <= 800
    assert all(c.source and c.page >= 1 for c in chunks)


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_documents(load_documents(KB)[:1], size=100, overlap=100)


@pytest.fixture(scope="module")
def temp_index(tmp_path_factory):
    cfg = Settings(chroma_dir=tmp_path_factory.mktemp("chroma"), collection="test_course")
    index = CourseIndex(cfg)
    index.build(KB, reset=True)
    return index


def test_search_returns_relevant_sourced_passages(temp_index):
    result = temp_index.search("A* evaluation function f = g + h", k=4)
    assert result.passages
    assert all(p.source and p.page >= 1 for p in result.passages)
    assert any("A*" in p.text or "heuristic" in p.text.lower() for p in result.passages)


def test_empty_index_raises_helpful_error(tmp_path):
    index = CourseIndex(Settings(chroma_dir=tmp_path / "empty", collection="empty"))
    with pytest.raises(IndexNotBuilt):
        index.search("anything")
