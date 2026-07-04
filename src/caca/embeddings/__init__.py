from .base import EmbeddingProvider


def get_default_provider() -> EmbeddingProvider | None:
    """The configured default embedding provider, or None if none is available yet.

    Returns None until a concrete local provider is chosen and implemented
    (decision caca-rhz / task caca-cn1). Callers must treat None as "skip
    embedding work" rather than an error: ingestion (scan/import) and
    keyword search are fully usable without it.
    """
    return None


__all__ = ["EmbeddingProvider", "get_default_provider"]
