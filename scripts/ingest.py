
"""Incremental, structure-aware PDF ingestion."""

import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path

import pdfplumber

logging.getLogger("pdfminer").setLevel(logging.ERROR)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# All PDFs are directly inside knowledge_base.
SOURCE = PROJECT_ROOT / "knowledge_base"

PROCESSED = PROJECT_ROOT / "storage" / "processed"
CHUNKS_DIR = PROCESSED / "chunks"
MANIFEST = PROCESSED / "manifest.json"

MAX_CHARS = 2200
OVERLAP_CHARS = 250

MANIFEST_VERSION = 1

FOOTER = re.compile(
    r"^German (?:A1|A2|B1|B2) Course —.*Page \d+ of \d+$"
)

UNIT_RE = re.compile(
    r"^(?:UNIT|Unit)\s+"
    r"(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|"
    r"ELEVEN|TWELVE|THIRTEEN|FOURTEEN|FIFTEEN|SIXTEEN|"
    r"SEVENTEEN|EIGHTEEN|NINETEEN|TWENTY(?:[- ]ONE|[- ]TWO|"
    r"[- ]THREE|[- ]FOUR|[- ]FIVE|[- ]SIX|[- ]SEVEN|"
    r"[- ]EIGHT|[- ]NINE)?|THIRTY|[0-9]+)\s*$",
    re.IGNORECASE
)

TOPIC_RE = re.compile(
    r"^(?:"
    r"The (?:nominative|accusative|dative|genitive) case"
    r"|The (?:definite|indefinite|negative) articles?"
    r"|The (?:present|simple past|past|future|present perfect|"
    r"simple present) tense"
    r"|The past participle"
    r"|The infinitive"
    r"|Personal pronouns"
    r"|Possessive pronouns"
    r"|Reflexive pronouns"
    r"|Modal verbs"
    r"|Separable verbs"
    r"|Inseparable verbs"
    r"|Irregular verbs"
    r"|Regular verbs"
    r"|Adjective endings"
    r"|Adjectives and adverbs"
    r"|Word order"
    r"|Sentence structure"
    r"|Questions and answers"
    r"|Prepositions"
    r"|Conjunctions and clauses"
    r"|Numbers and dates"
    r"|Capital letters for nouns"
    r"|Endings"
    r"|Verbs"
    r"|Nouns"
    r"|Articles"
    r"|Adjectives"
    r"|Pronouns"
    r"|Key to exercises and checklists"
    r"|Glossary of grammatical terms"
    r"|Common irregular verbs"
    r")$",
    re.IGNORECASE
)

EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u2300-\u23FF"
    "\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]"
)


# ============================================================
# CLEANING AND HASHING
# ============================================================

def clean(text):
    text = EMOJI.sub("", text or "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def safe_filename(name):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)


# ============================================================
# HEADING DETECTION
# ============================================================

def is_heading(line):
    line = line.strip()

    if not line or line.endswith(("?", "!", ".")):
        return False

    if re.match(r"^\d+\s+", line):
        return False

    return bool(UNIT_RE.match(line) or TOPIC_RE.match(line))


# ============================================================
# CHUNKING
# ============================================================

def split_sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def get_overlap(text):
    if len(text) <= OVERLAP_CHARS:
        return text

    tail = text[-OVERLAP_CHARS:]
    match = re.search(r"[.!?]\s+", tail)

    if match:
        tail = tail[match.end():]

    return tail.strip()


def process(pdf_path, source_hash):
    match = re.search(r"module_(\d+)", pdf_path.stem)
    module = int(match.group(1)) if match else None

    chunks = []

    buffer = ""
    section = "Introduction"
    unit = None

    start_page = 1
    end_page = 1

    def add(text, sec, page_start, page_end):
        text = text.strip()

        if not text:
            return

        chunk_index = len(chunks)

        chunk_id = hashlib.sha256(
            f"{source_hash}:{chunk_index}".encode("utf-8")
        ).hexdigest()[:24]

        chunks.append({
            "id": chunk_id,
            "module": module,
            "unit": unit,
            "section": sec,
            "page_start": page_start,
            "page_end": page_end,
            "source": pdf_path.name,
            "text": (
                f"{pdf_path.stem}\n"
                f"Unit: {unit or 'General'}\n"
                f"Section: {sec}\n"
                f"{text}"
            )
        })

    def flush():
        nonlocal buffer

        if buffer.strip():
            add(buffer, section, start_page, end_page)

        buffer = ""

    def append_text(text, page_number):
        nonlocal buffer, start_page, end_page

        sentences = split_sentences(text)
        pieces = []
        current = ""

        for sentence in sentences:
            if not sentence:
                continue

            if len(sentence) > MAX_CHARS:
                if current:
                    pieces.append(current)
                    current = ""

                for i in range(0, len(sentence), MAX_CHARS):
                    pieces.append(sentence[i:i + MAX_CHARS])

            elif len(current) + len(sentence) + 1 <= MAX_CHARS:
                current = f"{current} {sentence}".strip()

            else:
                if current:
                    pieces.append(current)
                current = sentence

        if current:
            pieces.append(current)

        for piece in pieces:
            if not buffer:
                start_page = page_number

            if len(buffer) + len(piece) + 2 > MAX_CHARS:
                previous = buffer
                flush()

                overlap = get_overlap(previous)
                buffer = (
                    f"{overlap}\n{piece}".strip()
                    if overlap else piece
                )

                start_page = page_number

            else:
                buffer = f"{buffer}\n{piece}".strip()

            end_page = page_number

    def update_heading(line, page_number):
        nonlocal section, unit, start_page, end_page

        if UNIT_RE.match(line):
            flush()
            unit = line.strip()
            section = "Introduction"
            start_page = page_number
            end_page = page_number
            return

        if TOPIC_RE.match(line):
            flush()
            section = line.strip()
            start_page = page_number
            end_page = page_number

    with pdfplumber.open(pdf_path) as pdf:

        total_pages = len(pdf.pages)

        print(f"  Pages: {total_pages}", flush=True)

        for number, original_page in enumerate(pdf.pages, 1):
            page = original_page
            vocabulary = []
            table_boxes = []

            # Extract recognized vocabulary tables.
            for table in page.find_tables():
                rows = table.extract()

                if not rows or not rows[0]:
                    continue

                header = clean(rows[0][0])

                if header == "Icon":
                    pairs = ((1, 2), (4, 5))
                elif header.startswith("German Word"):
                    pairs = ((0, 1), (2, 3))
                else:
                    continue

                for row in rows[1:]:
                    for de_index, en_index in pairs:
                        if de_index >= len(row):
                            continue

                        german = clean(row[de_index])

                        if not german:
                            continue

                        english = (
                            clean(row[en_index])
                            if en_index < len(row)
                            else ""
                        )

                        vocabulary.append(
                            f"{german} = {english}" if english else german
                        )

                table_boxes.append(table.bbox)

            # Exclude recognized table regions from normal text.
            for box in table_boxes:
                page = page.filter(
                    lambda obj, b=box:
                    not (
                        b[1] <= obj.get("top", -1) <= b[3]
                    )
                )

            extracted = page.extract_text() or ""

            for raw_line in extracted.splitlines():
                line = clean(raw_line)

                if not line or FOOTER.match(line):
                    continue

                if re.match(r"^(?:Unit|UNIT)\s+\d+\s+\d+$", line):
                    continue

                if is_heading(line):
                    update_heading(line, number)
                    continue

                append_text(line, number)

            # Group vocabulary entries.
            if vocabulary:
                flush()

                previous_section = section
                section = "Vocabulary"

                current = ""

                for entry in vocabulary:
                    if len(current) + len(entry) + 1 > MAX_CHARS:
                        if current:
                            add(current, section, number, number)
                        current = ""

                    current = f"{current}\n{entry}".strip()

                if current:
                    add(current, section, number, number)

                section = previous_section

            if number % 100 == 0:
                print(
                    f"  Processed {number}/{total_pages} pages",
                    flush=True
                )

    flush()

    return chunks


# ============================================================
# MANIFEST AND ATOMIC FILE WRITES
# ============================================================

def load_manifest():
    if not MANIFEST.exists():
        return {
            "version": MANIFEST_VERSION,
            "documents": {}
        }

    with MANIFEST.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("version") != MANIFEST_VERSION:
        raise RuntimeError(
            "Unsupported manifest version. Back up processed data first."
        )

    return data


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    os.replace(temporary, path)


def write_chunks(path, chunks):
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    os.replace(temporary, path)


# ============================================================
# INCREMENTAL INGESTION
# ============================================================

def main():
    prune = "--prune" in sys.argv
    print("=" * 60)
    print("German Tutor (A1–B1). Type 'exit' to stop.")
    print("=" * 60)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Source folder not found: {SOURCE}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    # Direct PDFs only: no courses subfolder.
    files = sorted(
        path for path in SOURCE.glob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not files:
        raise SystemExit(f"No PDFs found in {SOURCE}")

    manifest = load_manifest()
    documents = manifest["documents"]

    current_names = {path.name for path in files}

    added = 0
    modified = 0
    skipped = 0

    print(f"\nFound {len(files)} PDFs.\n")

    for pdf_path in files:
        name = pdf_path.name
        digest = sha256_file(pdf_path)

        old_entry = documents.get(name)

        cache_path = CHUNKS_DIR / (
            safe_filename(name) + ".jsonl"
        )

        # Skip only if both hash and cache are valid.
        if (
            old_entry
            and old_entry.get("sha256") == digest
            and cache_path.exists()
        ):
            skipped += 1
            print(
                f"[SKIP] {name} "
                f"({old_entry.get('chunk_count', 0)} chunks)"
            )
            continue

        if old_entry:
            modified += 1
            print(f"\n[MODIFIED] {name}")
        else:
            added += 1
            print(f"\n[NEW] {name}")

        chunks = process(pdf_path, digest)

        write_chunks(cache_path, chunks)

        documents[name] = {
            "sha256": digest,
            "chunk_file": cache_path.name,
            "chunk_count": len(chunks)
        }

        # Save after each completed document.
        manifest["documents"] = documents
        atomic_json(MANIFEST, manifest)

        print(f"  Saved {len(chunks)} chunks.", flush=True)

    # Remove chunks for deleted source PDFs, only when asked: an incomplete
    # knowledge_base folder must not silently wipe the processed course.
    missing = set(documents) - current_names
    deleted = missing if prune else set()
    if missing and not prune:
        print(f"Keeping {len(missing)} documents not found in knowledge_base "
              "(use --prune to delete them).")

    for name in sorted(deleted):
        entry = documents.pop(name)

        old_cache = CHUNKS_DIR / entry.get(
            "chunk_file",
            safe_filename(name) + ".jsonl"
        )

        if old_cache.exists():
            old_cache.unlink()

        print(f"[DELETED] {name}")

    manifest["documents"] = documents
    atomic_json(MANIFEST, manifest)

    total_chunks = sum(entry["chunk_count"] for entry in documents.values())

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"New PDFs:       {added}")
    print(f"Modified PDFs:  {modified}")
    print(f"Skipped PDFs:   {skipped}")
    print(f"Deleted PDFs:   {len(deleted)}")
    print(f"Total PDFs:     {len(documents)}")
    print(f"Total chunks:   {total_chunks}")
    print(f"Chunk files:    {CHUNKS_DIR}")
    print(f"Manifest:       {MANIFEST}")
    print("=" * 60)
    print("Next: python scripts/build_index.py")


if __name__ == "__main__":
    main()
