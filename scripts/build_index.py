"""Build or incrementally update SQLite and ChromaDB indexes (CEFR A1-B2).

Usage:
  python scripts/build_index.py              # Fresh build if missing, otherwise incremental merge
  python scripts/build_index.py --full       # Clean full rebuild of SQLite + vectors
  python scripts/build_index.py --no-vectors # Build SQLite index only
"""

import argparse
import shutil
import sqlite3
import time

import _bootstrap  # noqa: F401

from backend.app.core.config import settings
from backend.app.rag import corpus, embed, vectors

BATCH_SIZE = 16


def log(message):
    print(message, flush=True)


def get_chroma_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.vector_dir))
    signature = embed.signature()

    try:
        collection = client.get_collection("passages")
        metadata = collection.metadata or {}
        if metadata.get("embedder") != signature:
            raise RuntimeError(
                "Embedding model mismatch!\n"
                f"Collection model: {metadata.get('embedder')}\n"
                f"Current model: {signature}\n"
                "Run with --full to rebuild vectors for the new model."
            )
        log(f"Existing collection: {collection.count()} vectors")
        return collection
    except RuntimeError:
        raise
    except Exception:
        log("Creating new passages collection...")
        return client.create_collection(
            "passages",
            metadata={"hnsw:space": "cosine", "embedder": signature},
        )


def merge_sqlite_index(stage_path):
    target_path = settings.index_path
    stage = sqlite3.connect(str(stage_path))
    stage.row_factory = sqlite3.Row
    target = sqlite3.connect(str(target_path))
    target.row_factory = sqlite3.Row

    existing_count = target.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    log(f"Existing SQLite passages: {existing_count}")

    existing_keys = {(r["source"], r["text"]) for r in target.execute("SELECT source, text FROM passages")}
    next_id = target.execute("SELECT COALESCE(MAX(id), -1) + 1 FROM passages").fetchone()[0]

    new_passages = []
    for row in stage.execute("SELECT source, title, page, kind, text FROM passages"):
        key = (row["source"], row["text"])
        if key in existing_keys:
            continue
        new_passages.append({
            "id": next_id,
            "source": row["source"],
            "title": row["title"],
            "page": row["page"],
            "kind": row["kind"],
            "text": row["text"],
        })
        existing_keys.add(key)
        next_id += 1

    log(f"New passages detected: {len(new_passages)}")

    stage_pairs = stage.execute("SELECT german_key, english_key, german, english FROM pairs").fetchall()
    existing_pairs = {(r[0], r[1]) for r in target.execute("SELECT german_key, english_key FROM pairs")}
    new_pairs = [tuple(r) for r in stage_pairs if (r[0], r[1]) not in existing_pairs]

    stage_nouns = stage.execute("SELECT key, noun, article, plural, english, source FROM nouns").fetchall()
    stage_verbs = stage.execute("SELECT inf, english, ich, du, er, wir, ihr, perfect FROM verbs").fetchall()

    backup_path = target_path.with_name(target_path.stem + ".before_incremental_backup" + target_path.suffix)
    target.close()
    shutil.copy2(target_path, backup_path)
    target = sqlite3.connect(str(target_path))

    try:
        target.execute("BEGIN IMMEDIATE")
        for p in new_passages:
            target.execute(
                "INSERT INTO passages (id, source, title, page, kind, text) VALUES (?, ?, ?, ?, ?, ?)",
                (p["id"], p["source"], p["title"], p["page"], p["kind"], p["text"]),
            )
            target.execute(
                "INSERT INTO passages_fts(rowid, title, text) VALUES (?, ?, ?)",
                (p["id"], p["title"], p["text"]),
            )
        target.executemany("INSERT INTO pairs (german_key, english_key, german, english) VALUES (?, ?, ?, ?)", new_pairs)
        target.executemany("INSERT OR IGNORE INTO nouns VALUES (?, ?, ?, ?, ?, ?)", [tuple(r) for r in stage_nouns])
        target.executemany("INSERT OR REPLACE INTO verbs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [tuple(r) for r in stage_verbs])
        if new_pairs:
            target.execute("INSERT INTO examples(examples) VALUES ('rebuild')")
        target.commit()
    except Exception:
        target.rollback()
        raise
    finally:
        target.close()
        stage.close()

    log(f"New SQLite passages saved: {len(new_passages)}")
    log(f"New sentence pairs added: {len(new_pairs)}")
    log(f"SQLite backup: {backup_path}")
    return new_passages


def index_missing_vectors(collection):
    db = sqlite3.connect(str(settings.index_path))
    db.row_factory = sqlite3.Row
    rows = [dict(r) for r in db.execute("SELECT id, source, title, page, kind, text FROM passages ORDER BY id")]
    db.close()

    existing_ids = set(collection.get()["ids"])
    missing = [row for row in rows if str(row["id"]) not in existing_ids]
    log(f"Total SQLite passages: {len(rows)} | Already indexed: {len(rows) - len(missing)} | Missing: {len(missing)}")
    if not missing:
        log("All passages already have embeddings.")
        return

    total_batches = (len(missing) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_number, start in enumerate(range(0, len(missing), BATCH_SIZE), start=1):
        batch = missing[start:start + BATCH_SIZE]
        texts = [f"{r['title']}\n{r['text']}" for r in batch]
        t0 = time.perf_counter()
        matrix = embed.embed_documents(texts)
        if matrix is None or len(matrix) != len(batch):
            raise RuntimeError(f"Embedding failed in batch {batch_number}.")
        collection.add(
            ids=[str(r["id"]) for r in batch],
            embeddings=matrix.tolist(),
            documents=[r["text"] for r in batch],
            metadatas=[{
                "source": r["source"],
                "title": r["title"],
                "kind": r["kind"],
                "page": r["page"] or 0,
            } for r in batch],
        )
        log(f"Batch {batch_number}/{total_batches} ({len(batch)} passages) in {time.perf_counter()-t0:.2f}s | total={collection.count()}")


def main():
    parser = argparse.ArgumentParser(description="Build or incrementally update SQLite + Chroma indexes.")
    parser.add_argument("--full", action="store_true", help="Rebuild both SQLite and ChromaDB from scratch.")
    parser.add_argument("--no-vectors", action="store_true", help="Only build SQLite index.")
    parser.add_argument("--backend", choices=("local", "ollama"), help="Override EMBED_BACKEND for this build.")
    args = parser.parse_args()

    if args.backend:
        settings.embed_backend = args.backend

    started = time.perf_counter()
    chunks_dir = settings.processed_dir / "chunks"
    chunks = corpus.read_chunks(chunks_dir)
    if not chunks:
        raise SystemExit(f"No chunks found in {chunks_dir}. Run scripts/ingest.py first.")

    log(f"Chunks read: {len(chunks)}")
    fresh = args.full or not settings.index_path.exists()

    if fresh:
        log("Performing FULL build of SQLite index...")
        stats = corpus.build(chunks, settings.index_path)
        for k, v in stats.items():
            log(f"  {k:12} {v}")
        if settings.vector_search and not args.no_vectors:
            db = sqlite3.connect(str(settings.index_path))
            db.row_factory = sqlite3.Row
            passages = [dict(r) for r in db.execute("SELECT id, source, title, page, kind, text FROM passages ORDER BY id")]
            db.close()
            log(f"Building full vector index with {embed.signature()} ({len(passages)} passages)...")
            vstats = vectors.build(passages)
            log(f"Vectors built: {vstats}")
    else:
        collection = get_chroma_collection() if (settings.vector_search and not args.no_vectors) else None
        stage_path = settings.index_path.with_name("index_incremental_stage.db")
        stage_path.unlink(missing_ok=True)
        log("Building temporary stage index...")
        stats = corpus.build(chunks, stage_path)
        for k, v in stats.items():
            log(f"  {k:12} {v}")
        log("Merging into existing SQLite index...")
        merge_sqlite_index(stage_path)
        stage_path.unlink(missing_ok=True)
        if collection is not None:
            index_missing_vectors(collection)

    log(f"\nDone in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
