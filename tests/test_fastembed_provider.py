from caca.embeddings.fastembed_provider import FastEmbedProvider, model_dimension


def test_model_dimension_looks_up_known_model_without_loading_it():
    assert model_dimension("BAAI/bge-small-en-v1.5") == 384


def test_provider_reports_library_and_dimension_without_downloading():
    # Constructing the provider must not trigger a model download (that only
    # happens lazily inside embed(), on first actual use).
    provider = FastEmbedProvider()
    assert provider.library == "fastembed"
    assert provider.model_name == "BAAI/bge-small-en-v1.5"
    assert provider.dimension == 384
    assert provider._model is None
