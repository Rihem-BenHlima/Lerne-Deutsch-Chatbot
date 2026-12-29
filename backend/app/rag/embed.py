"""Turn text into vectors. Two interchangeable backends (EMBED_BACKEND in backend/.env):

  local   TF-IDF + truncated SVD ("LSA"), fitted on the course passages at index time. No download, about 1 ms
          per question. It captures word co-occurrence in the course (it knows "accusative" goes with
          "einen"/"Akkusativ"), not real meaning: "hello" and "Begrüßung" stay unrelated unless the lessons use them together.
  ollama  a real embedding model served by Ollama (default bge-m3, multilingual: `ollama pull bge-m3`).
          Real semantic similarity, but every question pays one embedding call.

Vectors are L2-normalised, so cosine similarity is a plain dot product."""

import logging
from functools import lru_cache

import httpx
import numpy as np

from backend.app.core.config import settings
from backend.app.rag.store import STOPWORDS

logger = logging.getLogger(__name__)

LSA_DIMENSIONS = 256
LSA_FILE = "lsa.joblib"


def signature() -> str:
    """Identifies the embedder. A vector index built with another one is never mixed in."""
    return "local-lsa-%d" % LSA_DIMENSIONS if settings.embed_backend == "local" else f"ollama-{settings.embed_model}"


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype("float32")


# ---------------------------------------------------------------- local (LSA)
def fit_local(texts: list[str]) -> np.ndarray:
    import joblib
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words=sorted(STOPWORDS)),
        TruncatedSVD(n_components=LSA_DIMENSIONS, random_state=0))
    vectors = model.fit_transform(texts)
    vectorizer, svd = model.steps[0][1], model.steps[-1][1]
    vectorizer.stop_words_ = None        # every term min_df dropped: introspection only, and the bulk of the file
    svd.components_ = svd.components_.astype("float32")
    settings.vector_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, settings.vector_dir / LSA_FILE, compress=3)
    _local_model.cache_clear()
    return _unit(vectors)


@lru_cache(maxsize=1)
def _local_model():
    import joblib
    path = settings.vector_dir / LSA_FILE
    return joblib.load(path) if path.exists() else None


# ---------------------------------------------------------------- ollama
def _ollama(texts: list[str], timeout: float) -> np.ndarray:
    response = httpx.post(settings.ollama_host + "/api/embed", timeout=timeout,
                          json={"model": settings.embed_model, "input": texts, "keep_alive": settings.keep_alive})
    response.raise_for_status()
    return _unit(np.array(response.json()["embeddings"], dtype="float32"))


# ---------------------------------------------------------------- public
def embed_documents(texts: list[str]) -> np.ndarray:
    if settings.embed_backend == "local":
        return fit_local(texts)
    batches = [_ollama(texts[i:i + 32], timeout=300) for i in range(0, len(texts), 32)]
    return np.vstack(batches)


def embed_query(text: str) -> np.ndarray | None:
    """One vector, or None when the embedder is not available (the caller then uses keyword search only)."""
    try:
        if settings.embed_backend == "local":
            model = _local_model()
            return None if model is None else _unit(model.transform([text]))[0]
        return _ollama([text], timeout=settings.embed_timeout)[0]
    except Exception as error:
        logger.warning("Query embedding failed (%s); using keyword search only.", error or type(error).__name__)
        return None
