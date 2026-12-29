
"""Read-only retrieval evaluation focused on German dative (Dativ)."""

import sys
import time
from pathlib import Path

import _bootstrap

ROOT = _bootstrap.ROOT
_bootstrap.save_log("evaluate_dativ.txt")

from backend.app.rag import retriever


QUESTIONS = [
    "Was ist der Dativ?",
    "Wann benutzt man den Dativ im Deutschen?",
    "Welche Verben brauchen den Dativ?",
    "Welche Präpositionen verlangen den Dativ?",
    "Wie bildet man den Dativ mit bestimmten Artikeln?",
    "Wie verändert sich der Artikel im Dativ: der, die, das?",
    "Was ist der Unterschied zwischen Nominativ und Dativ?",
    "Was ist der Unterschied zwischen Akkusativ und Dativ?",
    "Wie benutzt man mir, dir, ihm, ihr und uns?",
    "Wie verwendet man Dativ in einem einfachen deutschen Satz?",
]


def main():
    print("=" * 75)
    print("DATIV RETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"Index: {ROOT / 'storage' / 'index.db'}")
    print(f"Questions: {len(QUESTIONS)}")
    print("Mode: read-only retrieval")
    print("=" * 75)

    successful = 0
    failed = 0
    total_time = 0.0

    for number, question in enumerate(QUESTIONS, 1):
        print(f"\n{'-' * 75}")
        print(f"QUESTION {number}/{len(QUESTIONS)}: {question}")
        print("-" * 75)

        started = time.perf_counter()

        try:
            result = retriever.search(question, limit=5, char_budget=6000)
            elapsed = time.perf_counter() - started
            total_time += elapsed

            passages = result.get("passages", [])
            print(f"Concepts: {result.get('concepts', [])}")
            print(f"Time: {elapsed:.3f}s")
            print(f"Passages returned: {len(passages)}")

            if not passages:
                print("NO PASSAGES FOUND")
            else:
                for rank, passage in enumerate(passages, 1):
                    print(f"\nRANK {rank}")
                    print(f"ID: {passage.get('id')}")
                    print(f"Title: {passage.get('title', 'N/A')}")
                    print(f"Source: {passage.get('source', 'N/A')}")
                    print(f"Page: {passage.get('page', 'N/A')}")
                    print(f"Kind: {passage.get('kind', 'N/A')}")

                    text = passage.get("text", "")
                    print("Text:")
                    print(text[:900].replace("\n", " "))
                    if len(text) > 900:
                        print("...")

            successful += 1

        except Exception as exc:
            failed += 1
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print(f"\n{'=' * 75}")
    print("DATIV EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Completed: {successful}")
    print(f"Errors: {failed}")
    print(f"Total retrieval time: {total_time:.3f}s")
    if successful:
        print(f"Average time: {total_time / successful:.3f}s")
    print("\nReview the returned passages manually for Dativ relevance.")
    print("This script does not calculate relevance metrics or modify the database.")


if __name__ == "__main__":
    main()
