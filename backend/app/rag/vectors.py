"""Vector database (ChromaDB, stored on disk in storage/vectors) with graceful local fallback.

Every teaching passage is stored with its vector and metadata. A question is embedded the same way and
the database returns the closest passages with their cosine similarity (1.0 = same direction, 0 = unrelated).
When Ollama embeddings are unavailable (offline or timed out) and LOCAL_VECTOR_FALLBACK=true, an in-memory
TF-IDF + TruncatedSVD (LSA-256) cosine index over the SQLite passages is used so hybrid scoring and
cosine similarity diagnostics stay alive (clearly labeled as embedder='local-lsa-fallback')."""

import logging
import threading

import numpy as np

from backend.app.core.config import settings
from backend.app.rag import embed, store

logger = logging.getLogger(__name__)
COLLECTION = "passages"
_lock = threading.Lock()
_state: dict = {}
_fallback_lock = threading.Lock()
_fallback_state: dict = {}


def _client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(settings.vector_dir), settings=Settings(anonymized_telemetry=False))


def build(passages: list[dict]) -> dict:
    """(Re)build the collection from the index's passages. Called by scripts/build_index.py."""
    vectors = embed.embed_documents([f"{p['title']}\n{p['text']}" for p in passages])
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "embedder": embed.signature()})
    for start in range(0, len(passages), 1000):
        batch = passages[start:start + 1000]
        collection.add(
            ids=[str(p["id"]) for p in batch],
            embeddings=vectors[start:start + 1000].tolist(),
            documents=[p["text"] for p in batch],
            metadatas=[{
                "source": p["source"],
                "title": p["title"],
                "kind": p["kind"],
                "page": p["page"] or 0,
            } for p in batch],
        )
    _state.clear()
    _fallback_state.clear()
    return {"vectors": collection.count(), "dimensions": vectors.shape[1], "embedder": embed.signature()}


def _collection():
    """The collection, or None if there is none or it was built with a different embedder."""
    with _lock:
        if "collection" not in _state:
            collection = None
            if settings.vector_dir.exists():
                try:
                    found = _client().get_collection(COLLECTION)
                    if (found.metadata or {}).get("embedder") == embed.signature():
                        collection = found
                    else:
                        logger.warning(
                            "Vector index was built with %s but EMBED_BACKEND is %s: run "
                            "python scripts/build_index.py. Using fallback / keyword search.",
                            (found.metadata or {}).get("embedder"), embed.signature(),
                        )
                except Exception:
                    pass
            _state["collection"] = collection
        return _state["collection"]


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype("float32")


def _ensure_local_fallback():
    """Build an in-memory TF-IDF + LSA-256 index from SQLite passages once (read-only)."""
    key = str(settings.index_path)
    with _fallback_lock:
        if _fallback_state.get("key") == key:
            return _fallback_state["model"], _fallback_state["ids"], _fallback_state["matrix"]
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_pipeline

            rows = store.query("SELECT id, title, text FROM passages ORDER BY id")
            if not rows:
                return None, [], None
            ids = [int(r["id"]) for r in rows]
            texts = [f"{r['title']}\n{r['text']}" for r in rows]
            # First query warms the cache (~1.5 s); subsequent queries use fast dot-product (~2 ms).
            dims = min(embed.LSA_DIMENSIONS, max(2, len(texts) - 1))
            model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words=sorted(store.STOPWORDS)),
                TruncatedSVD(n_components=dims, random_state=0),
            )
            matrix = _unit(model.fit_transform(texts))
            _fallback_state.update({"key": key, "model": model, "ids": ids, "matrix": matrix})
            logger.info("Initialized in-memory local LSA-%d fallback index (%d passages).", dims, len(ids))
            return model, ids, matrix
        except Exception as error:
            logger.warning("Local LSA fallback unavailable: %s", error)
            _fallback_state.update({"key": key, "model": None, "ids": [], "matrix": None})
            return None, [], None


def fallback_search(text: str, limit: int = 20) -> list[tuple[int, float]]:
    model, ids, matrix = _ensure_local_fallback()
    if model is None or matrix is None or not ids:
        return []
    qv = _unit(model.transform([text]))[0]
    if not np.any(qv):
        return []
    sims = matrix @ qv
    k = min(limit, len(ids))
    top = np.argsort(-sims)[:k]
    return [(ids[i], round(float(sims[i]), 4)) for i in top]


def available() -> bool:
    return settings.vector_search and _collection() is not None


def min_similarity_for(source: str) -> float:
    return settings.local_cosine_min_similarity if source.startswith("local") else settings.cosine_min_similarity


def search_with_meta(text: str, limit: int = 20) -> tuple[list[tuple[int, float]], str]:
    """Return ([(passage_id, cosine_similarity)], source_label)."""
    if not settings.vector_search:
        return [], "off"

    # bge-m3 and the 4B chat model do not both fit in 4 GB. Loading the embedder
    # evicts the chat model, and the answer then waits several seconds to reload it.
    if settings.query_with_local_vectors and settings.local_vector_fallback:
        hits = fallback_search(text, limit)
        if hits:
            return hits, "local-lsa-fallback"

    collection = _collection()
    if collection is not None:
        query = embed.embed_query(text)
        if query is not None:
            result = collection.query(query_embeddings=[query.tolist()], n_results=limit)
            hits = [(int(i), round(1.0 - float(d), 4)) for i, d in zip(result["ids"][0], result["distances"][0])]
            return hits, embed.signature()

    if settings.local_vector_fallback:
        hits = fallback_search(text, limit)
        if hits:
            return hits, "local-lsa-fallback"

    return [], "none"


def search(text: str, limit: int = 20) -> list[tuple[int, float]]:
    """[(passage id, cosine similarity)] best first. Empty if vector search is off or unavailable."""
    hits, _ = search_with_meta(text, limit)
    return hits
