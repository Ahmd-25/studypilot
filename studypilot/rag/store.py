"""Vector store: build the index and search it.

Chroma is used as a persistent local vector database (one folder, no server).
Embeddings are computed by our own EmbeddingModel and passed to Chroma
explicitly, so the embedding backend can change without touching the store.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from studypilot.config import Settings, settings as default_settings
from studypilot.rag.embeddings import EmbeddingModel, build_embeddings
from studypilot.rag.loader import Chunk, Document, chunk_documents, load_documents
from studypilot.schemas import Passage, SearchResult


class IndexNotBuilt(RuntimeError):
    """Raised when the vector store is empty or missing."""


@dataclass
class IndexStats:
    documents: int
    chunks: int
    pages: int
    embedding_model: str
    collection: str
    path: str


class CourseIndex:
    def __init__(self, cfg: Settings | None = None, embeddings: EmbeddingModel | None = None):
        self.cfg = cfg or default_settings
        self.embeddings = embeddings or build_embeddings(self.cfg)
        self._client = None
        self._collection = None

    # -- chroma plumbing ---------------------------------------------------
    def _collection_handle(self):
        if self._collection is not None:
            return self._collection
        import chromadb

        self.cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.cfg.chroma_dir))
        name = f"{self.cfg.collection}-{self.embeddings.name}".replace("/", "-")
        try:
            self._collection = self._client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )
        except Exception:  # chroma >= 1.x prefers an explicit configuration
            self._collection = self._client.get_or_create_collection(name=name)
        return self._collection

    # -- build -------------------------------------------------------------
    def build(self, kb_dir: Path | None = None, reset: bool = False) -> IndexStats:
        kb_dir = kb_dir or self.cfg.kb_dir
        docs: list[Document] = load_documents(kb_dir)
        if not docs:
            raise FileNotFoundError(f"No supported documents in {kb_dir}")
        chunks: list[Chunk] = chunk_documents(docs, self.cfg.chunk_size, self.cfg.chunk_overlap)
        collection = self._collection_handle()

        if reset:
            try:
                self._client.delete_collection(collection.name)
            except Exception:
                pass
            self._collection = None
            collection = self._collection_handle()
        elif collection.count() > 0:
            return IndexStats(
                documents=len({d.source for d in docs}),
                chunks=collection.count(),
                pages=len(docs),
                embedding_model=self.embeddings.name,
                collection=collection.name,
                path=str(self.cfg.chroma_dir),
            )

        batch = 100
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            collection.add(
                ids=[f"{c.source}:{c.page}:{c.index}" for c in part],
                documents=[c.text for c in part],
                metadatas=[
                    {"source": c.source, "page": c.page, "title": c.title, "chunk": c.index}
                    for c in part
                ],
                embeddings=self.embeddings.embed_documents([c.text for c in part]),
            )
        return IndexStats(
            documents=len({d.source for d in docs}),
            chunks=collection.count(),
            pages=len(docs),
            embedding_model=self.embeddings.name,
            collection=collection.name,
            path=str(self.cfg.chroma_dir),
        )

    # -- search ------------------------------------------------------------
    def count(self) -> int:
        try:
            return self._collection_handle().count()
        except Exception:
            return 0

    def search(self, query: str, k: int | None = None) -> SearchResult:
        k = k or self.cfg.top_k
        if self.count() == 0:
            raise IndexNotBuilt(
                "The course index is empty. Build it once with: "
                "python -m studypilot.rag.build_index"
            )
        result = self._collection_handle().query(
            query_embeddings=[self.embeddings.embed_query(query)],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        passages: list[Passage] = []
        for text, meta, dist in zip(docs, metas, dists):
            passages.append(
                Passage(
                    text=text,
                    source=str(meta.get("source", "")),
                    title=str(meta.get("title", "")),
                    page=int(meta.get("page", 0) or 0),
                    chunk=int(meta.get("chunk", 0) or 0),
                    score=round(1.0 - float(dist), 4),
                )
            )
        message = "" if passages else "No passages matched. Try different keywords."
        return SearchResult(query=query, passages=passages, message=message)
