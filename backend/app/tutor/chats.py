"""Lightweight local SQLite store for chat history and opt-in cross-chat memory.

Stored in `storage/chats.db`, completely separate from `storage/index.db` so rebuilding
the course index never erases user conversations. Everything stays 100% local on disk."""

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from backend.app.core.config import settings
from backend.app.rag.store import STOPWORDS

_lock = threading.Lock()
_init_path = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    global _init_path
    path = settings.chats_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=10.0)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")

    if _init_path != str(path):
        db.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id, id);
            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                content,
                chat_id UNINDEXED,
                role UNINDEXED,
                tokenize="unicode61 remove_diacritics 2"
            );
        """)
        db.commit()
        _init_path = str(path)
    return db


_TITLE_PREFIXES = re.compile(
    r"^(?:explain\s+simply|give\s+3\s+natural\s+german\s+examples\s+of|"
    r"give\s+another\s+example\s+of|check\s+my\s+german\s+sentence|"
    r"let's\s+practice\s+a\s+natural\s+german\s+dialogue\s+about|"
    r"quiz\s+me\s+on)\s*:?\s*",
    re.IGNORECASE,
)

# Short, human-friendly topic titles (checked in priority order).
_TOPIC_RULES: list[tuple[str, str]] = [
    (r"\b(?:dativ|dative)\b.*\b(?:akkusativ|accusative)\b|\b(?:akkusativ|accusative)\b.*\b(?:dativ|dative)\b|\bmir\b.*\bmich\b|\bihm\b.*\bihn\b", "Dativ vs Akkusativ"),
    (r"\bobwohl\b.*\btrotzdem\b|\btrotzdem\b.*\bobwohl\b", "obwohl vs trotzdem"),
    (r"\bweil\b.*\bdenn\b|\bdenn\b.*\bweil\b", "weil vs denn"),
    (r"\bsein\b.*\bhaben\b|\bhaben\b.*\bsein\b", "sein vs haben"),
    (r"\bkein\b.*\bnicht\b|\bnicht\b.*\bkein\b", "nicht vs kein"),
    (r"\bkennen\b.*\bwissen\b|\bwissen\b.*\bkennen\b", "kennen vs wissen"),
    (r"\bals\b.*\bwenn\b|\bwenn\b.*\bwann\b", "als, wenn & wann"),
    (r"\bdu\b.*\bsie\b|\bsie\b.*\bdu\b", "du vs Sie"),
    (r"\b(?:dativ|dative)\b.*\b(?:pronouns?|pronomen)\b|\b(?:personalpronomen|pronouns?|pronomen)\b.*\b(?:dativ|dative)\b", "Dativ Pronouns"),
    (r"\b(?:akkusativ|accusative)\b.*\b(?:pronouns?|pronomen)\b|\b(?:personalpronomen|pronouns?|pronomen)\b.*\b(?:akkusativ|accusative)\b", "Akkusativ Pronouns"),
    (r"\b(?:dativ|dative)\b.*\b(?:articles?|artikel)\b|\b(?:articles?|artikel)\b.*\b(?:dativ|dative)\b", "Dativ Articles"),
    (r"\b(?:akkusativ|accusative)\b.*\b(?:articles?|artikel)\b|\b(?:articles?|artikel)\b.*\b(?:akkusativ|accusative)\b", "Akkusativ Articles"),
    (r"\bpersonal\s*pronoun|\bpersonalpronomen|\bpronouns?\b|\bpronomen\b", "Personal Pronouns"),
    (r"\bkonjunktiv\s*(?:ii|2)\b", "Konjunktiv II"),
    (r"\bkonjunktiv\s*(?:i|1)\b|\bindirekte\s+rede\b|\bindirect\s+speech\b", "Konjunktiv I"),
    (r"\bplusquamperfekt\b|\bpluperfect\b", "Plusquamperfekt"),
    (r"\bvorgangspassiv\b|\bzustandspassiv\b|\bpassiv\b|\bpassive\b", "Passive Voice"),
    (r"\brelativsatz|\brelativsätze|\brelative\s+clause", "Relative Clauses"),
    (r"\bn-?deklination|\bn-declension|\bweak\s+nouns?", "n-Deklination"),
    (r"\bnominalisier|\bnominaliz|\bnominalstil", "Nominalisierung"),
    (r"\bwechselpräposition|\btwo-way\s+preposition", "Two-Way Prepositions"),
    (r"\btrennbar|\bseparable\s+verb", "Separable Verbs"),
    (r"\buntrennbar|\binseparable\s+verb", "Inseparable Verbs"),
    (r"\bmodalverb|\bmodal\s+verb|\bmöchte\b|\bmögen\b", "Modal Verbs"),
    (r"\bperfekt\b|\bpartizip\b", "Perfekt Tense"),
    (r"\bpräteritum\b|\bsimple\s+past\b", "Präteritum"),
    (r"\bimperativ|\bcommands?\b", "Imperativ"),
    (r"\bbeschwerdebrief|\bcomplaint\s+letter|\bformal\s+letter", "Formal Letter"),
    (r"\bword\s+order|\bsatzbau|\bwortstellung|\bsentence\s+structure|\btekamolo", "Word Order"),
    (r"\bkonnektor|\bconnector|\bconjunction|\bkonjunktion", "Connectors"),
    (r"\bintroduc|\bvorstellen|\bwie\s+heißt|\bwoher\s+kommst", "Self-Introduction"),
    (r"\buhrzeit|\btell(?:ing)?\s+the\s+time|\bwie\s+spät|\b\d{1,2}:\d{2}\b", "Telling the Time"),
    (r"\bgenitiv|\bgenitive", "Genitiv Case"),
    (r"\bdativ|\bdative", "Dativ Case"),
    (r"\bakkusativ|\baccusative|\beinen\b.*\bein\b", "Akkusativ Case"),
    (r"\bnominativ|\bnominative", "Nominativ Case"),
    (r"\bplural|\bmehrzahl", "Noun Plurals"),
    (r"\barticles?\b|\bartikel\b|\bder,?\s*die,?\s*(?:und|and|or|oder)?\s*das\b", "German Articles"),
    (r"\bpreposition|\bpräposition", "Prepositions"),
    (r"\badjectiv|\badjektiv", "Adjectives"),
    (r"\bfarben|\bcolou?rs?\b", "German Colors"),
    (r"\brestaurant|\bcoffee|\bkaffee|\bbäckerei|\bbakery|\bfood|\bessen", "Food & Ordering"),
    (r"\bhotel|\bwohnung|\bapartment|\broom", "Housing & Hotel"),
    (r"\bdoctor|\barzt|\bkrank|\bheadache|\bkopfschmerzen", "Health & Doctor"),
    (r"\bbahnhof|\bfahrkarte|\btrain\s+ticket|\bdirection", "Travel & Directions"),
    (r"\bfamily|\bfamilie", "Family Vocab"),
    (r"\bnumbers?|\bzahlen|\bcount", "German Numbers"),
    (r"\bweather|\bwetter|\brain|\bregnet", "Weather Talk"),
    (r"\bgreet|\bbegrü|\bhallo\b|\bwie\s+geht", "Greetings"),
    (r"\bquestion\s+words?|\bfragew|\bw-?fragen", "Question Words"),
    (r"\balphabet|\bpronunc|\bspell|\bbuchstab|\bumlaut", "Pronunciation"),
]

_TITLE_STOP = STOPWORDS | frozenset(
    "tell explain check practice dialogue quiz sentence sentences example examples give simple simply "
    "natural make help need want about into with from your this that these those what which where "
    "when why how does did would could should kann kannst man mir dir dich mich wir ihr uns euch "
    "einem einer einen eines den dem des keine keinen keinem keiner sagt heißt bedeutet unterschied "
    "zwischen benutzen benutzt verwendet bildet funktionieren richtig falsch".split()
)


def make_title(text: str, limit: int = 34) -> str:
    """Create a brief, topic-based conversation title (never a raw copy of the sentence)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return "New Chat"

    low = cleaned.casefold()
    # 1. Explicit intent patterns first
    if low.startswith("check my german sentence"):
        return "Sentence Check"
    if low.startswith("let's practice a natural german dialogue"):
        return "Dialogue Practice"
    if low.startswith("quiz me on"):
        rest = _TITLE_PREFIXES.sub("", cleaned).strip()
        topic = make_title(rest, limit=26) if rest else "Practice"
        return f"Quiz: {topic}"[:limit].rstrip()
    if m := re.search(r"\b(?:conjugat\w*|konjugier\w*)\s+(?:the\s+)?(?:german\s+)?(?:verb\s+)?[\"']?([a-zäöüß]{2,20})\b", low):
        if m.group(1) not in ("verb", "verbs", "man", "regular", "irregular", "german"):
            return f"Verb: {m.group(1)}"
    if m := re.search(r"\b(?:what does|was bedeutet|was heißt|meaning of)\s+[\"']?([a-zäöüß]{2,24})[\"']?", low):
        if m.group(1) not in ("the", "it", "this", "that", "der", "die", "das"):
            word = m.group(1)
            return f"Meaning: {word}"
    if m := re.search(r"\bdifference between\s+([a-zäöüß-]+)\s+and\s+([a-zäöüß-]+)\b", low):
        return f"{m.group(1)} vs {m.group(2)}"[:limit]
    if m := re.search(r"\bunterschied zwischen\s+([a-zäöüß-]+)\s+und\s+([a-zäöüß-]+)\b", low):
        return f"{m.group(1)} vs {m.group(2)}"[:limit]

    # 2. Grammar & real-life topic rules
    stripped = _TITLE_PREFIXES.sub("", cleaned).strip() or cleaned
    for pattern, label in _TOPIC_RULES:
        if re.search(pattern, stripped, re.IGNORECASE):
            return label

    # 3. Fallback: extract up to 3 meaningful keywords (short & topic-focused)
    words = [w for w in re.findall(r"[A-Za-zÄÖÜäöüß-]+", stripped) if w.lower() not in _TITLE_STOP and len(w) > 2]
    if not words:
        words = re.findall(r"[A-Za-zÄÖÜäöüß-]+", stripped)[:2]
    title = " ".join(w if (w[:1].isupper() and w[1:].islower()) else w.capitalize() for w in words[:3])
    if len(title) > limit:
        title = title[:limit - 1].rsplit(" ", 1)[0].rstrip(" ,.;:-") + "…"
    return title or "German Topic"


def create_chat(title: str = "New conversation") -> dict:
    chat_id = uuid.uuid4().hex[:12]
    now = _now_iso()
    with _lock:
        db = _connect()
        try:
            db.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (chat_id, make_title(title), now, now),
            )
            db.commit()
        finally:
            db.close()
    return {"id": chat_id, "title": make_title(title), "created_at": now, "updated_at": now, "message_count": 0}


def ensure_chat(chat_id: str | None, first_question: str) -> dict:
    if chat_id:
        existing = get_chat_meta(chat_id)
        if existing:
            return existing
    return create_chat(make_title(first_question))


def get_chat_meta(chat_id: str) -> dict | None:
    with _lock:
        db = _connect()
        try:
            row = db.execute("SELECT id, title, created_at, updated_at FROM chats WHERE id = ?", (chat_id,)).fetchone()
            return dict(row) if row else None
        finally:
            db.close()


def list_chats(limit: int = 60, query: str = "") -> list[dict]:
    with _lock:
        db = _connect()
        try:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = db.execute(
                    """
                    SELECT c.id, c.title, c.created_at, c.updated_at,
                           COUNT(m.id) AS message_count
                    FROM chats c
                    LEFT JOIN messages m ON m.chat_id = c.id
                    WHERE c.title LIKE ? OR m.content LIKE ?
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC
                    LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    """
                    SELECT c.id, c.title, c.created_at, c.updated_at,
                           COUNT(m.id) AS message_count
                    FROM chats c
                    LEFT JOIN messages m ON m.chat_id = c.id
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            db.close()


def get_chat(chat_id: str) -> dict | None:
    with _lock:
        db = _connect()
        try:
            chat = db.execute("SELECT id, title, created_at, updated_at FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not chat:
                return None
            msgs = db.execute(
                "SELECT id, role, content, meta_json, created_at FROM messages WHERE chat_id = ? ORDER BY id ASC",
                (chat_id,),
            ).fetchall()
            return {
                **dict(chat),
                "messages": [
                    {
                        "id": m["id"],
                        "role": m["role"],
                        "content": m["content"],
                        "meta": json.loads(m["meta_json"] or "{}"),
                        "created_at": m["created_at"],
                    }
                    for m in msgs
                ],
            }
        finally:
            db.close()


def append_message(chat_id: str, role: str, content: str, meta: dict | None = None, update_title_from: str | None = None) -> None:
    if not content.strip():
        return
    now = _now_iso()
    meta_json = json.dumps(meta or {}, ensure_ascii=False)
    with _lock:
        db = _connect()
        try:
            cur = db.execute(
                "INSERT INTO messages (chat_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (chat_id, role, content, meta_json, now),
            )
            # Only index valid learning messages for memory recall (skip refusals / errors).
            route = (meta or {}).get("route", "")
            if route not in ("refused", "out_of_scope"):
                db.execute(
                    "INSERT INTO messages_fts (rowid, content, chat_id, role) VALUES (?, ?, ?, ?)",
                    (cur.lastrowid, content, chat_id, role),
                )
            if update_title_from:
                db.execute(
                    "UPDATE chats SET title = ?, updated_at = ? WHERE id = ? AND title = 'New conversation'",
                    (make_title(update_title_from), now, chat_id),
                )
            db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            db.commit()
        finally:
            db.close()


def delete_chat(chat_id: str) -> bool:
    with _lock:
        db = _connect()
        try:
            db.execute("DELETE FROM messages_fts WHERE chat_id = ?", (chat_id,))
            cur = db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            db.commit()
            return cur.rowcount > 0
        finally:
            db.close()


def recall_memory(question: str, exclude_chat_id: str | None = None, limit: int = 3, max_chars: int | None = None) -> list[dict]:
    """Find concise relevant turns from previous conversations for opt-in cross-chat memory."""
    terms = [
        t for t in dict.fromkeys(re.findall(r"\w+", (question or "").lower()))
        if t not in STOPWORDS and len(t) > 2
    ][:12]
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)
    budget = max_chars or settings.memory_max_chars

    with _lock:
        db = _connect()
        try:
            sql = """
                SELECT m.content, m.role, m.chat_id, c.title, bm25(messages_fts) AS rank
                FROM messages_fts
                JOIN messages m ON m.id = messages_fts.rowid
                JOIN chats c ON c.id = m.chat_id
                WHERE messages_fts MATCH ?
            """
            args: list = [match]
            if exclude_chat_id:
                sql += " AND m.chat_id != ?"
                args.append(exclude_chat_id)
            sql += " ORDER BY rank LIMIT ?"
            args.append(limit * 2)
            rows = db.execute(sql, tuple(args)).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            db.close()

    recalled, used = [], 0
    seen_texts = set()
    for r in rows:
        snippet = re.sub(r"\s+", " ", r["content"]).strip()[:190]
        if snippet in seen_texts or len(snippet) < 12:
            continue
        if used + len(snippet) > budget:
            break
        seen_texts.add(snippet)
        recalled.append({"role": r["role"], "chat_title": r["title"], "text": snippet})
        used += len(snippet)
        if len(recalled) >= limit:
            break
    return recalled


def clear_all_chats() -> int:
    with _lock:
        db = _connect()
        try:
            db.execute("DELETE FROM messages_fts")
            cur = db.execute("DELETE FROM chats")
            db.commit()
            return cur.rowcount
        finally:
            db.close()
