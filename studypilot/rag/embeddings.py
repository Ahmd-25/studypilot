"""Embedding models.

Three backends, chosen by EMBEDDING_BACKEND (default ``auto``):

* ``openai``  - OpenAI text-embedding-3-small (best quality, needs a key)
* ``st``      - a local sentence-transformers model (no key, needs the package)
* ``hashing`` - deterministic hashed bag-of-words vectors (no key, no download)

``auto`` picks openai when OPENAI_API_KEY is set, otherwise hashing, so the
project runs on any machine. The hashing backend is weaker than a real embedding
model on paraphrases but it is exact on technical vocabulary, which is what most
course questions use - and it keeps the whole pipeline runnable offline.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

from studypilot.config import Settings, settings as default_settings

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "was", "were",
    "for", "on", "with", "as", "by", "at", "from", "that", "this", "it", "be",
    "which", "what", "how", "why", "when", "does", "do", "can", "we", "you",
}


class EmbeddingModel(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9\u0600-\u06FF]+", text.lower())
    words = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


class HashingEmbeddings:
    """Signed hashing trick over word unigrams + bigrams, L2 normalised."""

    name = "hashing-384"
    dim = 384

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        counts: dict[str, int] = {}
        for tok in _tokens(text):
            counts[tok] = counts.get(tok, 0) + 1
        for tok, tf in counts.items():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log(tf))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OpenAIEmbeddings:
    name = "openai-text-embedding-3-small"
    dim = 1536

    def __init__(self, model: str = "text-embedding-3-small"):
        from langchain_openai import OpenAIEmbeddings as _LC

        self._model = _LC(model=model)
        self.name = f"openai-{model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._model.embed_query(text)


class SentenceTransformerEmbeddings:
    name = "sentence-transformers-all-MiniLM-L6-v2"
    dim = 384

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = f"st-{model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.encode(texts, normalize_embeddings=True)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embeddings(cfg: Settings | None = None) -> EmbeddingModel:
    cfg = cfg or default_settings
    backend = (cfg.embedding_backend or "auto").lower()

    if backend == "auto":
        if os.getenv("OPENAI_API_KEY"):
            backend = "openai"
        elif _module_exists("sentence_transformers"):
            backend = "st"
        else:
            backend = "hashing"

    if backend == "openai":
        return OpenAIEmbeddings(cfg.embedding_model)
    if backend == "st":
        return SentenceTransformerEmbeddings()
    if backend == "hashing":
        return HashingEmbeddings()
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}' (use auto, openai, st or hashing)")


def _module_exists(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None
