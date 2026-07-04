from pathlib import Path

import platformdirs

from .base import EmbeddingProvider

_provider: EmbeddingProvider | None = None


def get_default_provider() -> EmbeddingProvider | None:
    """The configured default embedding provider.

    Currently always the local fastembed provider (decision caca-rhz).
    Returning None is still supported/handled by callers (ingestion and
    keyword search work fine without it) in case a future config option
    disables embedding entirely.
    """
    global _provider
    if _provider is None:
        from .fastembed_provider import FastEmbedProvider

        cache_dir = Path(platformdirs.user_cache_dir("caca")) / "fastembed"
        _provider = FastEmbedProvider(cache_dir=cache_dir)
    return _provider


__all__ = ["EmbeddingProvider", "get_default_provider"]
