
"""Read-only retrieval evaluation focused on German question formation."""

import sys
import time
from pathlib import Path

import _bootstrap

ROOT = _bootstrap.ROOT
_bootstrap.save_log("evaluate_question_formation.txt")

from backend.app.rag import retriever


QUESTIONS = [
    "Wie bildet man Fragen auf Deutsch?",
    "Wie stellt man eine W-Frage?",
    "Was sind die deutschen Fragewörter?",
    "Wann benutzt man wer, was, wo und wann?",
    "Wie bildet man eine Ja-Nein-Frage?",
    "Wo steht das Verb in einer deutschen Frage?",
    "Wie bildet man Fragen mit einem Fragewort und einem Verb?",
    "Was ist der Unterschied zwischen W-Fragen und Ja-Nein-Fragen?",
    "Wie fragt man nach dem Namen, dem Wohnort und dem Alter?",
    "Wie stellt man einfache Fragen auf dem Niveau A1?",
]


def main():
    print("=" * 75)
    print("QUESTION FORMATION RETRIEVAL EVALUATION")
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
    print("QUESTION FORMATION EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Completed: {successful}")
    print(f"Errors: {failed}")
    print(f"Total retrieval time: {total_time:.3f}s")
    if successful:
        print(f"Average time: {total_time / successful:.3f}s")
    print("\nReview the returned passages manually for question-formation relevance.")
    print("This script does not calculate relevance metrics or modify the database.")


if __name__ == "__main__":
    main()
