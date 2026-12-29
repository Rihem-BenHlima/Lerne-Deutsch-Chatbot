"""Turn processed chunks into a search index (CEFR A1-B2).

Three kinds of data, stored separately because they are used differently:
  passages  - teaching material (lessons, modules, textbooks, A1-B2). Goes to the LLM.
  examples  - German = English sentence pairs. Searched for example sentences.
  lexicon / verbs - structured facts, answered directly without the LLM.
Word-frequency dumps are skipped: they are counts, not teaching material."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

PASSAGE_CHARS = 900
SKIP_SOURCES = ("Word_Frequency", "German_A1_Tutor_Knowledge_Base_Review")

BOILERPLATE = re.compile(
    r"^(Hier kannst du das Video sehen\.|You can watch the video here\.|/ ?LearnGermanOriginal \d+"
    r"|German (?:A1|A2|B1|B2) .*Page \d+ of \d+|Seite \d+|-{5,}|\(cid:\d+\))$"
)
INLINE_CID = re.compile(r"\(cid:\d+\)\s*")
INLINE_BR = re.compile(r"\s*<br\s*/?>\s*", re.IGNORECASE)
PDF_ARROW_FI = re.compile(r"(?<=\S)\s+fi\s+(?=\S)")
EXAM_PATTERNS = ("sd_1", "modellsatz", "uebungssatz")

NOUN = re.compile(
    r"(der|die|das) ([A-ZÄÖÜ][\wäöüß-]*) \(([^)]+)\) (?:=|–|-) (.+?)(?=\s+(?:der|die|das) [A-ZÄÖÜ][\wäöüß-]* \(|$)"
)
VERB_ROW = re.compile(
    r"^(?P<inf>[a-zäöüß]+) \(to (?P<en>[^)]*?)\)? (?P<ich>\S+) (?P<du>\S+) (?P<er>\S+) (?P<wir>\S+) (?P<ihr>\S+)(?P<rest> .*)?$"
)

# High-frequency core paradigms (A1-B2). Kept explicit because PDF table layouts split rows across lines.
CORE_VERBS = {
    "sein": ("to be", "bin", "bist", "ist", "sind", "seid", "ist gewesen"),
    "haben": ("to have", "habe", "hast", "hat", "haben", "habt", "hat gehabt"),
    "werden": ("to become", "werde", "wirst", "wird", "werden", "werdet", "ist geworden"),
    "wissen": ("to know (a fact)", "weiß", "weißt", "weiß", "wissen", "wisst", "hat gewusst"),
    "kennen": ("to know (be familiar with)", "kenne", "kennst", "kennt", "kennen", "kennt", "hat gekannt"),
    "tun": ("to do", "tue", "tust", "tut", "tun", "tut", "hat getan"),
    "können": ("can", "kann", "kannst", "kann", "können", "könnt", "hat gekonnt"),
    "müssen": ("must / have to", "muss", "musst", "muss", "müssen", "müsst", "hat gemusst"),
    "wollen": ("to want to", "will", "willst", "will", "wollen", "wollt", "hat gewollt"),
    "dürfen": ("may / be allowed to", "darf", "darfst", "darf", "dürfen", "dürft", "hat gedurft"),
    "sollen": ("should", "soll", "sollst", "soll", "sollen", "sollt", "hat gesollt"),
    "mögen": ("to like", "mag", "magst", "mag", "mögen", "mögt", "hat gemocht"),
    "möchten": ("would like", "möchte", "möchtest", "möchte", "möchten", "möchtet", ""),
    "gehen": ("to go", "gehe", "gehst", "geht", "gehen", "geht", "ist gegangen"),
    "kommen": ("to come", "komme", "kommst", "kommt", "kommen", "kommt", "ist gekommen"),
    "machen": ("to make / do", "mache", "machst", "macht", "machen", "macht", "hat gemacht"),
    "essen": ("to eat", "esse", "isst", "isst", "essen", "esst", "hat gegessen"),
    "trinken": ("to drink", "trinke", "trinkst", "trinkt", "trinken", "trinkt", "hat getrunken"),
    "sprechen": ("to speak", "spreche", "sprichst", "spricht", "sprechen", "sprecht", "hat gesprochen"),
    "lesen": ("to read", "lese", "liest", "liest", "lesen", "lest", "hat gelesen"),
    "schreiben": ("to write", "schreibe", "schreibst", "schreibt", "schreiben", "schreibt", "hat geschrieben"),
    "fahren": ("to drive / go", "fahre", "fährst", "fährt", "fahren", "fahrt", "ist gefahren"),
    "sehen": ("to see", "sehe", "siehst", "sieht", "sehen", "seht", "hat gesehen"),
    "nehmen": ("to take", "nehme", "nimmst", "nimmt", "nehmen", "nehmt", "hat genommen"),
    "geben": ("to give", "gebe", "gibst", "gibt", "geben", "gebt", "hat gegeben"),
    "finden": ("to find", "finde", "findest", "findet", "finden", "findet", "hat gefunden"),
    "bleiben": ("to stay / remain", "bleibe", "bleibst", "bleibt", "bleiben", "bleibt", "ist geblieben"),
    "stehen": ("to stand", "stehe", "stehst", "steht", "stehen", "steht", "hat gestanden"),
    "arbeiten": ("to work", "arbeite", "arbeitest", "arbeitet", "arbeiten", "arbeitet", "hat gearbeitet"),
    "wohnen": ("to live", "wohne", "wohnst", "wohnt", "wohnen", "wohnt", "hat gewohnt"),
    "lernen": ("to learn", "lerne", "lernst", "lernt", "lernen", "lernt", "hat gelernt"),
    "kaufen": ("to buy", "kaufe", "kaufst", "kauft", "kaufen", "kauft", "hat gekauft"),
    "helfen": ("to help", "helfe", "hilfst", "hilft", "helfen", "helft", "hat geholfen"),
    "verstehen": ("to understand", "verstehe", "verstehst", "versteht", "verstehen", "versteht", "hat verstanden"),
    "lassen": ("to let / leave", "lasse", "lässt", "lässt", "lassen", "lasst", "hat gelassen"),
    "liegen": ("to lie", "liege", "liegst", "liegt", "liegen", "liegt", "hat gelegen"),
    "bringen": ("to bring", "bringe", "bringst", "bringt", "bringen", "bringt", "hat gebracht"),
    "denken": ("to think", "denke", "denkst", "denkt", "denken", "denkt", "hat gedacht"),
}


def title_of(source: str) -> str:
    stem = source.removesuffix(".pdf")
    lesson = re.match(r"([AB][12])-Lesson-(\d+)-(.+)", stem)
    if lesson:
        return f"{lesson[1]} Lesson {lesson[2]}: {lesson[3].replace('-', ' ').replace('22', '')}"
    module = re.match(r"module_0?(\d+)_(.+)", stem)
    if module:
        return f"Module {module[1]}: {module[2].replace('_', ' ')}"
    return stem.replace("_", " ").replace("-", " ")


def is_exam_source(source: str) -> bool:
    low = source.lower()
    return any(p in low for p in EXAM_PATTERNS)


def clean_line(text: str) -> str:
    text = INLINE_CID.sub("• ", text)
    text = INLINE_BR.sub(" ", text)
    text = PDF_ARROW_FI.sub(" → ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def body_lines(text: str) -> list[str]:
    """Chunk text minus the 3-line header ingest.py adds, page furniture, and PDF glyph artifacts."""
    lines = text.split("\n")
    if len(lines) > 3 and lines[1].startswith("Unit:"):
        lines = lines[3:]
    cleaned = []
    for raw in lines:
        line = raw.strip()
        if not line or BOILERPLATE.match(line):
            continue
        line = clean_line(line)
        if line:
            cleaned.append(line)
    return cleaned


def split_passages(lines: list[str]) -> list[str]:
    out, current = [], ""
    for line in lines:
        if current and len(current) + len(line) + 1 > PASSAGE_CHARS:
            out.append(current)
            tail = current.rsplit("\n", 1)[-1]          # one line of overlap
            current = tail if len(tail) < 150 else ""
        current = f"{current}\n{line}".strip()
    if len(current) > 40:
        out.append(current)
    return out


def parse_nouns(text: str) -> list[tuple]:
    # Rejoin wrapped lines and support both single-entry lines and multi-column noun lists.
    text = re.sub(r"\n(?!(der|die|das) [A-ZÄÖÜ])", " ", text)
    found = []
    for line in text.split("\n"):
        for m in NOUN.finditer(line.strip()):
            plural = m[3].strip()
            if plural in ("no pl.", "kein Plural"):
                plural = "kein Plural"
            elif plural == "pl.":
                plural = "Plural"
            found.append((m[2], m[1], plural, m[4].strip()[:80]))
    return found


def parse_verbs(text: str) -> dict:
    verbs = {}
    for line in text.split("\n"):
        m = VERB_ROW.match(line.strip())
        if not m:
            continue
        inf, ich, wir = m["inf"], m["ich"], m["wir"]
        if inf in CORE_VERBS or not inf.endswith(("n",)):
            continue
        if not all(re.fullmatch(r"[a-zäöüß]+", m[k]) for k in ("ich", "du", "er", "wir", "ihr")):
            continue
        if not ich.endswith("e") or wir[:2] != inf[:2]:
            continue
        perfect = re.search(r"\b(hat|ist) [a-zäöüß]+(t|en)\b", m["rest"] or "")
        verbs[inf] = (f"to {m['en']}", ich, m["du"], m["er"], wir, m["ihr"], perfect[0] if perfect else "")
    return verbs


def read_chunks(chunks_dir: Path) -> list[dict]:
    """All cached chunks written by scripts/ingest.py (one .jsonl per source document)."""
    chunks = []
    for path in sorted(chunks_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            chunks += [json.loads(line) for line in f if line.strip()]
    return chunks


def build(chunks: list[dict], index_path: Path) -> dict:
    passages, seen, examples, nouns, verbs = [], set(), {}, {}, dict(CORE_VERBS)

    for chunk in chunks:
        source = chunk["source"]
        if source.startswith(SKIP_SOURCES):
            continue
        lines = body_lines(chunk["text"])

        if source.startswith("Sentence_"):
            pending_de = None
            for line in lines:
                if line.startswith("DE: "):
                    pending_de = line[4:].strip()
                    continue
                if line.startswith("EN: ") and pending_de:
                    examples.setdefault((pending_de, line[4:].strip()), None)
                    pending_de = None
                    continue
                pending_de = None
                german, sep, english = line.partition(" = ")
                if sep and german.endswith((".", "!", "?")) and english.endswith((".", "!", "?")):
                    examples.setdefault((german.strip(), english.strip()), None)
            continue

        if source.startswith(("module_07", "nouns")):
            for noun, article, plural, english in parse_nouns("\n".join(lines)):
                nouns.setdefault(noun.lower(), (noun, article, plural, english, source))
        if source.startswith("module_08"):
            for inf, forms in parse_verbs("\n".join(lines)).items():
                verbs.setdefault(inf, forms)

        whole = "\n".join(lines)
        pieces = [whole] if re.match(r"^[AB][12]-Lesson", source) and len(whole) <= 1600 else split_passages(lines)
        for piece in pieces:
            key = (source, piece)
            if key in seen or len(piece) < 40:
                continue
            seen.add(key)
            kind = "exam" if is_exam_source(source) else "teaching"
            passages.append({
                "id": len(passages),
                "source": source,
                "title": title_of(source),
                "page": chunk.get("page_start"),
                "kind": kind,
                "text": piece,
            })

    index_path.parent.mkdir(parents=True, exist_ok=True)
    temp = index_path.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    db.executescript("""
        CREATE TABLE passages(id INTEGER PRIMARY KEY, source TEXT, title TEXT, page INTEGER, kind TEXT, text TEXT);
        CREATE VIRTUAL TABLE passages_fts USING fts5(title, text, tokenize="unicode61 remove_diacritics 2");
        CREATE TABLE pairs(german_key INTEGER, english_key INTEGER, german TEXT, english TEXT);
        CREATE VIRTUAL TABLE examples USING fts5(german, english, content='pairs', content_rowid='rowid',
                                                 tokenize="unicode61 remove_diacritics 2");
        CREATE TABLE nouns(key TEXT PRIMARY KEY, noun TEXT, article TEXT, plural TEXT, english TEXT, source TEXT);
        CREATE TABLE verbs(inf TEXT PRIMARY KEY, english TEXT, ich TEXT, du TEXT, er TEXT, wir TEXT, ihr TEXT, perfect TEXT);
    """)
    db.executemany("INSERT INTO passages VALUES(:id,:source,:title,:page,:kind,:text)", passages)
    db.executemany("INSERT INTO passages_fts(rowid,title,text) VALUES(:id,:title,:text)", passages)
    db.executemany(
        "INSERT INTO pairs VALUES(?,?,?,?)",
        ((phrase_hash(g), phrase_hash(e), g, e) for g, e in examples),
    )
    db.execute("INSERT INTO examples(examples) VALUES('rebuild')")
    db.execute("CREATE INDEX pairs_de ON pairs(german_key)")
    db.execute("CREATE INDEX pairs_en ON pairs(english_key)")
    db.executemany("INSERT INTO nouns VALUES(?,?,?,?,?,?)", [(k, *v) for k, v in nouns.items()])
    db.executemany("INSERT INTO verbs VALUES(?,?,?,?,?,?,?,?)", [(k, *v) for k, v in verbs.items()])
    db.execute("PRAGMA user_version = 2")      # keep equal to store.SCHEMA_VERSION
    db.commit()
    db.close()
    temp.replace(index_path)

    return {
        "chunks_read": len(chunks),
        "passages": len(passages),
        "documents": len({p["source"] for p in passages}),
        "examples": len(examples),
        "nouns": len(nouns),
        "verbs": len(verbs),
    }


def phrase_hash(text: str) -> int:
    """56-bit hash of phrase_key(text): an 8-byte number instead of a copy of the sentence."""
    return int.from_bytes(hashlib.blake2b(phrase_key(text).encode(), digest_size=7).digest(), "big")


def phrase_key(text: str) -> str:
    """Case- and punctuation-insensitive key for exact phrase lookup."""
    return " ".join(re.findall(r"\w+", text.lower()))
