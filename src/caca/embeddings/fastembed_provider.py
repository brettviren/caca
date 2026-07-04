"""Concrete EmbeddingProvider backed by the fastembed library.

Chosen as the initial local/offline embedding backend (decision caca-rhz):
no session content is ever sent anywhere for embedding. Model weights
(public model files, not session data) are fetched once from Hugging Face
on first use and cached under the given cache_dir.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .base import EmbeddingProvider

LIBRARY = "fastembed"
DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def model_dimension(model_name: str) -> int:
    from fastembed import TextEmbedding

    for info in TextEmbedding.list_supported_models():
        if info["model"] == model_name:
            return info["dim"]
    raise ValueError(f"unknown fastembed model: {model_name}")


class FastEmbedProvider(EmbeddingProvider):
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, cache_dir: Path | None = None):
        self._model_name = model_name
        self._dimension = model_dimension(model_name)
        self._cache_dir = cache_dir
        self._model = None  # lazily loaded (and downloaded, on first use) by _get_model()

    @property
    def library(self) -> str:
        return LIBRARY

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._get_model()
        return [vector.tolist() for vector in model.embed(list(texts))]

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir) if self._cache_dir else None,
            )
        return self._model
