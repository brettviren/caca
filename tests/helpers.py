"""Shared test-only helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from caca.embeddings.base import EmbeddingProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic, dependency-free stand-in for a real embedding model.

    Hashes each text into a fixed-length vector so tests can exercise the
    embedding pipeline without downloading real model weights.
    """

    def __init__(self, dimension: int = 8, model_name: str = "fake-hash"):
        self._dimension = dimension
        self._model_name = model_name

    @property
    def library(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i % len(digest)] / 255.0 for i in range(self._dimension)]
