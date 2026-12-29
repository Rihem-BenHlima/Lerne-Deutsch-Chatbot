
from backend.app.core.config import settings
from backend.app.rag import embed, retriever, vectors


def test_vector_database_is_built_and_returns_similarities():
    assert vectors.available()
    hits = vectors.search("When do I use einen instead of ein?", 5)
    assert len(hits) == 5
    assert all(-1.0 <= similarity <= 1.0 for _, similarity in hits)
    assert [s for _, s in hits] == sorted(
        (s for _, s in hits), reverse=True
    )


def test_hybrid_results_carry_similarity(monkeypatch):
    monkeypatch.setattr(settings, "ollama_host", "http://127.0.0.1:9")
    found = retriever.search("How do modal verbs work?")
    assert found["passages"] and any(
        p["similarity"] is not None for p in found["passages"]
    )


def test_fusion_rewards_agreement_and_weights_the_vector_side():
    assert retriever.fuse([1, 2, 3], [3, 9])[0] == 3

    old = settings.vector_weight
    try:
        settings.vector_weight = 0.0
        assert retriever.fuse([1, 2, 3], [9, 8])[:3] == [1, 2, 3]
    finally:
        settings.vector_weight = old


def test_vector_search_off_means_keyword_only():
    settings.vector_search = False
    try:
        assert vectors.search("accusative") == []
        assert retriever.search("accusative case")["passages"]
    finally:
        settings.vector_search = True


def test_index_built_with_another_embedder_is_never_used(monkeypatch):
    monkeypatch.setattr(settings, "embed_backend", "ollama")
    monkeypatch.setattr(settings, "embed_model", "different-test-model")
    monkeypatch.setattr(settings, "local_vector_fallback", False)
    vectors._state.clear()

    try:
        assert vectors.search("accusative") == []
    finally:
        vectors._state.clear()


def test_embedding_failure_falls_back_to_keyword_search(monkeypatch):
    monkeypatch.setattr(settings, "embed_backend", "ollama")
    monkeypatch.setattr(settings, "ollama_host", "http://127.0.0.1:9")
    assert embed.embed_query("hello") is None
