"""Read-only evaluation of the complete RAG retrieval pipeline."""

import sys
import time
from collections import Counter
from pathlib import Path

import _bootstrap

_bootstrap.save_log("evaluate_retriever.txt")

from backend.app.core.config import settings
from backend.app.rag import retriever


QUESTIONS = [
    "Wie heißt du?",
    "Wie ist die Satzstellung im deutschen Hauptsatz?",
    "Personalpronomen ich du er sie es",
    "Wie konjugiert man das Verb sein?",
    "Wann benutzt man der die und das?",
    "What is the German word order?",
    "Explain the accusative case",
    "Woher kommst du?",
    "Wie bildet man den Plural?",
    "What are German modal verbs?",
    "Wie benutzt man nicht und kein?",
    "Wie sagt man die Uhrzeit auf Deutsch?",
    "Wie stellt man sich auf Deutsch vor?",
    "What is the difference between haben and sein?",
]


def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def main():
    section("CONFIGURATION")
    print("Index:", settings.index_path)
    print("Vector K:", settings.vector_k)
    print("Vector weight:", settings.vector_weight)
    print("RRF K:", settings.rrf_k)
    print("Max passages:", settings.max_passages)
    print("Context characters:", settings.context_chars)

    section("RETRIEVAL EVALUATION")

    successful = 0
    failed = 0

    for number, question in enumerate(QUESTIONS, 1):
        print("\n" + "-" * 75)
        print(f"QUESTION {number}/{len(QUESTIONS)}: {question}")

        started = time.perf_counter()

        try:
            result = retriever.search(
                question,
                limit=5,
                char_budget=6000,
            )

            elapsed = time.perf_counter() - started
            passages = result["passages"]
            names = result["concepts"]

            successful += 1

            print("Concepts:", names)
            print("Elapsed:", f"{elapsed:.2f}s")
            print("Results:", len(passages))

            source_counts = Counter()
            total_chars = 0
            ids = []

            for rank, row in enumerate(passages, 1):
                passage_id = row["id"]
                title = row.get("title", "N/A")
                source = row.get("source", "N/A")
                kind = row.get("kind", "N/A")
                text = row.get("text", "")
                similarity = row.get("similarity")

                ids.append(passage_id)
                source_counts[source] += 1
                total_chars += len(text)

                print(f"\n  Rank {rank}")
                print("  ID:", passage_id)
                print("  Title:", title)
                print("  Source:", source)
                print("  Kind:", kind)
                print("  Similarity:", similarity)
                print("  Text:", text[:350].replace("\n", " "))

            section_ok = (
                len(ids) == len(set(ids))
                and len(passages) <= 5
                and total_chars <= 6000
                and all(count <= retriever.MAX_PER_SOURCE
                        for count in source_counts.values())
            )

            print("\n  UNIQUE IDS:", len(ids) == len(set(ids)))
            print("  SOURCE LIMIT:", all(
                count <= retriever.MAX_PER_SOURCE
                for count in source_counts.values()
            ))
            print("  CHARACTER BUDGET:", f"{total_chars}/6000")
            print("  STRUCTURAL CHECK:", "PASS" if section_ok else "FAIL")

        except Exception as exc:
            failed += 1
            print("ERROR:", type(exc).__name__, str(exc))

    section("SUMMARY")
    print("Questions:", len(QUESTIONS))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Title cache:", retriever._titled.cache_info())
    print("\nEvaluation completed. No database records were modified.")


if __name__ == "__main__":
    main()
