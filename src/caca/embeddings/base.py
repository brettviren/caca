"""Provider-agnostic embedding interface.

Concrete providers (e.g. the local/offline model chosen in caca-rhz) implement
this so callers (the session roll-up refresh routine, semantic search) never
depend on a specific embedding library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str:
        """Stable identifier for the model/version producing these embeddings.

        Stored alongside each vector so staleness can be detected if the
        provider or model is later changed.
        """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Length of the vectors returned by embed()."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order as input."""
