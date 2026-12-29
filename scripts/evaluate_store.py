"""Read-only evaluation of the SQLite RAG storage layer."""

import sys
from pathlib import Path

import _bootstrap

_bootstrap.save_log("evaluate_store.txt")

from backend.app.core.config import settings
from backend.app.rag import store


def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def main():
    db_path = settings.index_path

    section("1. DATABASE")
    print("Index path:", db_path)
    print("Exists:", db_path.exists())

    if not db_path.exists():
        print("FAIL: SQLite index not found.")
        return

    db = store._connection()

    version = db.execute("PRAGMA user_version").fetchone()[0]
    print("Schema version:", version)
    print("Expected version:", store.SCHEMA_VERSION)

    tables = [
        row[0]
        for row in store.query(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]
    print("Tables:", tables)

    section("2. INDEX COUNTS")

    for table in ("passages", "passages_fts", "examples"):
        if table not in tables:
            print(f"{table}: MISSING")
            continue

        try:
            count = store.query(f"SELECT COUNT(*) FROM {table}")[0][0]
            print(f"{table}: {count:,} rows")
        except Exception as exc:
            print(f"{table}: ERROR - {exc}")

    section("3. FTS QUERY GENERATION")

    questions = [
        "Wie heißt du?",
        "Wie ist die Satzstellung im deutschen Hauptsatz?",
        "Personalpronomen ich du er sie es",
        "Wie konjugiert man das Verb sein?",
        "Wann benutzt man der die und das?",
        "What is the German word order?",
        "Explain the accusative case",
    ]

    for question in questions:
        print("\nQuestion:", question)
        print("OR query:", store.fts_query(question))
        print("AND query:", store.fts_query(question, " AND "))

    section("4. BM25 SEARCH")

    for question in questions:
        print("\nQuestion:", question)

        try:
            ids = store.bm25(question, limit=5)
            print("Returned IDs:", ids)

            if ids:
                rows = store.passages(ids)

                print("Passages returned:", len(rows))

                for rank, passage in enumerate(rows, 1):
                    print(f"\n  Rank {rank}:")
                    print("  ID:", passage.get("id"))
                    print("  Title:", passage.get("title", "N/A"))

                    text = (
                        passage.get("text")
                        or passage.get("content")
                        or passage.get("chunk")
                        or ""
                    )
                    print("  Text:", str(text)[:250].replace("\n", " "))

                returned_ids = [p["id"] for p in rows]
                print("ID/order preserved:", returned_ids == ids)
            else:
                print("No BM25 results.")

        except Exception as exc:
            print("ERROR:", type(exc).__name__, str(exc))

    section("5. PASSAGE ORDER TEST")

    sample_ids = store.bm25("German language", limit=5)

    if sample_ids:
        requested = list(reversed(sample_ids))
        returned = store.passages(requested)
        returned_ids = [p["id"] for p in returned]

        print("Requested order:", requested)
        print("Returned order:", returned_ids)
        print("PASS:", requested == returned_ids)
    else:
        print("Skipped: no sample IDs found.")

    section("6. EXAMPLE SEARCH")

    for question in (
        "Haus",
        "Ich heiße",
        "Guten Morgen",
        "Ich komme aus Deutschland",
    ):
        print("\nQuestion:", question)

        try:
            results = store.examples(question, limit=3)
            print("Results:", len(results))

            for german, english in results:
                print("German:", german)
                print("English:", english)

        except Exception as exc:
            print("ERROR:", type(exc).__name__, str(exc))

    section("7. EMPTY INPUT TESTS")

    print("Empty FTS query:", repr(store.fts_query("")))
    print("Empty BM25:", store.bm25("", limit=5))
    print("Empty passages:", store.passages([]))
    print("Empty examples:", store.examples(""))

    section("EVALUATION COMPLETE")
    print("No database records were modified.")


if __name__ == "__main__":
    main()
