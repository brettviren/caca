from tests.helpers import FakeEmbeddingProvider


def test_fake_provider_deterministic_and_shaped():
    provider = FakeEmbeddingProvider(dimension=8)
    vectors = provider.embed(["hello", "world", "hello"])
    assert len(vectors) == 3
    assert all(len(v) == 8 for v in vectors)
    assert vectors[0] == vectors[2]
    assert vectors[0] != vectors[1]
    assert provider.dimension == 8
    assert provider.library
    assert provider.model_name
