"""Provider-agnostic embedding interface.

Concrete providers (e.g. the local fastembed-based one chosen in caca-rhz)
implement this so callers (the embedding refresh routines, semantic search)
never depend on a specific embedding library. `library` and `model_name` are
exposed separately (not one opaque id) because every stored vector must
record exactly which library+model pairing produced it -- that pairing is
what fresh query text must be re-embedded with for similarity search to be
meaningful, and it lets more than one model's embeddings coexist in the db
(e.g. across a future model migration) without ambiguity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def library(self) -> str:
        """Name of the embedding library/backend, e.g. 'fastembed'."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the specific model, e.g. 'BAAI/bge-small-en-v1.5'."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Length of the vectors returned by embed()."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order as input."""
