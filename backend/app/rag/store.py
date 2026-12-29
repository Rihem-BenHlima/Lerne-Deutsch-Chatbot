"""Read-only access to the SQLite index (one connection per thread, opened once)."""

import re
import sqlite3
import threading

from backend.app.core.config import settings

STOPWORDS = frozenset("""a an and are as at be can could do does explain for from german germany give how i in
is it me mean means my of on or please say should tell that the this to use what when where which with would
you your der die das und ist ich wie was es ein eine auf deutsch mir bitte more example examples about
difference between some learn help words word""".split())

SCHEMA_VERSION = 2          # 2: hashed phrase keys, search table without its own copy of the sentences

_local = threading.local()


def _connection() -> sqlite3.Connection:
    path = settings.index_path
    if getattr(_local, "path", None) != path:
        if not path.exists():
            raise FileNotFoundError(f"Search index not found at {path}. Run: python scripts/build_index.py")
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        if (found := db.execute("PRAGMA user_version").fetchone()[0]) != SCHEMA_VERSION:
            db.close()
            raise RuntimeError(
                f"The search index at {path} is from another version of the project "
                f"(format {found}, expected {SCHEMA_VERSION}). Rebuild it: python scripts/build_index.py"
            )
        db.row_factory = sqlite3.Row
        _local.db, _local.path = db, path
    return _local.db


def query(sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    return _connection().execute(sql, args).fetchall()


def _content_terms(text: str) -> list[str]:
    return [
        t for t in dict.fromkeys(re.findall(r"\w+", text.lower()))
        if t not in STOPWORDS and len(t) > 1
    ]


def fts_query(text: str, operator: str = " OR ", prefix: bool = False) -> str:
    terms = _content_terms(text)[:30]
    if prefix:
        # Prefix matching helps German plurals/compounds (e.g. Relativsatz* / Relativsätze) and short typos.
        return operator.join(f'"{t[:-2] if len(t) >= 6 else t}"*' for t in terms if len(t) >= 3)
    return operator.join(f'"{t}"' for t in terms)


def bm25(text: str, limit: int = 20) -> list[int]:
    match = fts_query(text)
    if match:
        rows = query(
            "SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? "
            "ORDER BY bm25(passages_fts, 4.0, 1.0) LIMIT ?",
            (match, limit),
        )
        if rows:
            return [r[0] for r in rows]

    # Fallback: stemmed/prefix FTS query when exact token matching finds nothing.
    prefix_match = fts_query(text, prefix=True)
    if not prefix_match:
        return []
    rows = query(
        "SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? "
        "ORDER BY bm25(passages_fts, 4.0, 1.0) LIMIT ?",
        (prefix_match, limit),
    )
    return [r[0] for r in rows]


def passages(ids: list[int]) -> list[dict]:
    """Passages in the order of `ids`."""
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    rows = {r["id"]: dict(r) for r in query(f"SELECT * FROM passages WHERE id IN ({marks})", tuple(ids))}
    return [rows[i] for i in ids if i in rows]


def examples(text: str, limit: int = 3) -> list[tuple[str, str]]:
    """Short example sentences containing all the content words of `text`."""
    match = fts_query(text, " AND ")
    if not match:
        return []
    rows = query(
        "SELECT german, english FROM examples WHERE examples MATCH ? "
        "ORDER BY length(german) LIMIT ?",
        (match, limit),
    )
    return [(r[0], r[1]) for r in rows]
