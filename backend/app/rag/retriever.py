"""Retrieval: BM25 keyword search fused with cosine vector similarity (CEFR A1-B2).

Ranking improvements:
- Normalized reciprocal-rank fusion (RRF) with cosine-similarity boost and low-cosine demotion.
- Cleans residual PDF artifacts like inline (cid:127), <br> tags, and broken arrow 'fi'.
- Demotes raw wordlist pages and pure checklist pages on grammar/case questions.
- Keeps Nominative, Accusative, and Dative articles & pronouns strictly separated.
- Past-exam passages receive a penalty unless the student asks for exam practice.
- Exposes similarity scores, similarity source, and a low_confidence flag for UI transparency."""

import re
from collections import defaultdict
from functools import lru_cache

from backend.app.core.config import settings
from backend.app.rag import concepts, store, vectors

CANDIDATES = 25
MAX_PER_SOURCE = 2

_CID_RE = re.compile(r"\(cid:\d+\)\s*")
_BR_RE = re.compile(r"\s*<br\s*/?>\s*", re.IGNORECASE)
_ARROW_FI_RE = re.compile(r"(?<=\S)\s+fi\s+(?=\S)")
_SPACE_RE = re.compile(r"[ \t]{2,}")

# Normalized score adjustments (RRF scores are typically ~0.01 - 0.035).
EXAM_PENALTY = 0.008
WORDLIST_GRAMMAR_PENALTY = 0.016
CHECKLIST_PENALTY = 0.018
LOW_COSINE_PENALTY = 0.005
INTRODUCTION_BONUS = 0.010
GENERAL_PRONOUN_BONUS = 0.016
PRONOUN_TABLE_BONUS = 0.004
SPECIALIZED_PRONOUN_PENALTY = 0.014
CASE_EXACT_MATCH_BONUS = 0.015
WRONG_CASE_PENALTY = 0.016
COSINE_SCORE_WEIGHT = 0.015

EXAM_QUERY = re.compile(
    r"\b(exam|modellsatz|prüfung|uebungssatz|übungssatz|test paper|mock exam|goethe exam)\b",
    re.IGNORECASE,
)
VOCAB_LIST_QUERY = re.compile(
    r"\b(colou?rs?|farben|wortliste|vocabulary list|word list|how do you say|translate|meaning)\b",
    re.IGNORECASE,
)
GRAMMAR_CONCEPTS = {
    "dative", "dative_pronouns", "dative_articles",
    "accusative", "accusative_pronouns", "accusative_articles",
    "dative_accusative", "nominative", "genitive",
    "personal_pronouns", "possessives", "articles",
    "modal_verbs", "separable_verbs", "inseparable_verbs",
    "perfect", "plusquamperfekt", "war_hatte", "futur", "passive",
    "konjunktiv_1", "konjunktiv_2", "relative_clauses", "connectors",
    "nominalisierung", "n_deklination", "sentence_structure", "prepositions",
}


def clean_display_text(text: str) -> str:
    """Remove residual PDF extraction noise like inline (cid:127), <br>, or arrow 'fi'."""
    if not text:
        return ""
    text = _CID_RE.sub("• ", text)
    text = _BR_RE.sub(" ", text)
    text = _ARROW_FI_RE.sub(" → ", text)
    return _SPACE_RE.sub(" ", text).strip()


def _is_exam(row: dict) -> bool:
    if row.get("kind") == "exam":
        return True
    src = (row.get("source") or "").lower()
    return any(tok in src for tok in ("modellsatz", "uebungssatz", "sd_1"))


def _is_wordlist(row: dict) -> bool:
    src = (row.get("source") or "").lower()
    return any(tok in src for tok in ("wortliste", "wortschatz"))


def _is_checklist(row: dict) -> bool:
    text = (row.get("text") or "").casefold()
    return "checklist" in text and "do you know" in text


@lru_cache(maxsize=1)
def _titled(index_path) -> dict[str, list[int]]:
    """Concept -> IDs of passages whose title matches that concept."""
    found = defaultdict(list)
    for row in store.query("SELECT id, title FROM passages ORDER BY id"):
        for name in concepts.detect(row["title"]):
            found[name].append(row["id"])
    return found


def fuse(keyword: list[int], vector: list[int]) -> list[int]:
    """Weighted reciprocal-rank fusion of keyword and vector rankings."""
    score = defaultdict(float)
    for weight, ranking in ((1.0, keyword), (settings.vector_weight, vector)):
        for rank, passage_id in enumerate(ranking):
            score[passage_id] += weight / (settings.rrf_k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


def _explicit_pronoun_case(question: str) -> bool:
    terms = {"dativ", "dative", "akkusativ", "accusative", "genitiv", "genitive", "possessiv", "possessive"}
    words = set(re.findall(r"\w+", question.casefold()))
    return bool(words & terms)


def _score_adjustment(
    row: dict,
    question: str,
    names: list[str],
    titled: set[int],
    sim: float | None,
    min_sim: float,
    wants_exam: bool,
) -> float:
    """Return additive score adjustment; positive values improve rank."""
    title = row["title"]
    text = row["text"]
    title_cf = title.casefold()
    text_cf = text.casefold()
    name_set = set(names)
    adj = 0.0

    if not wants_exam and _is_exam(row):
        adj -= EXAM_PENALTY

    # Grammar/case questions should pull teaching guides, not raw alphabetical wordlists or checklists.
    if (name_set & GRAMMAR_CONCEPTS) and not VOCAB_LIST_QUERY.search(question):
        if _is_wordlist(row):
            adj -= WORDLIST_GRAMMAR_PENALTY
        if _is_checklist(row):
            adj -= CHECKLIST_PENALTY

    if sim is not None:
        if sim >= min_sim:
            adj += COSINE_SCORE_WEIGHT * max(0.0, sim)
        else:
            adj -= LOW_COSINE_PENALTY

    if "introductions" in name_set and row["id"] in titled:
        adj += INTRODUCTION_BONUS

    # ── Strict Dative / Accusative / Nominative separation ──
    asks_dat = bool(name_set & {"dative", "dative_pronouns", "dative_articles"})
    asks_acc = bool(name_set & {"accusative", "accusative_pronouns", "accusative_articles"})
    asks_both = (asks_dat and asks_acc) or ("dative_accusative" in name_set)

    if asks_dat and not asks_both:
        if "dativ" in title_cf or "dative" in title_cf:
            adj += CASE_EXACT_MATCH_BONUS
        if ("akkusativ" in title_cf or "accusative" in title_cf) and "dativ" not in title_cf:
            adj -= WRONG_CASE_PENALTY
        # Avoid nominative-only article lessons when user asks for Dativ Artikel
        if re.search(r"lesson\s+(19|20|21)\b", title_cf):
            adj -= WRONG_CASE_PENALTY
        # Prefer dedicated Dative pronoun table/lesson for dative pronoun queries
        if "dative_pronouns" in name_set:
            if "personalpronomen im dativ" in title_cf or "4. dative personal pronouns" in text_cf:
                adj += CASE_EXACT_MATCH_BONUS + 0.008
        # Prefer Dative case overview/articles for article or general dative queries
        elif "dative_articles" in name_set:
            if "2. dative articles" in text_cf or "3. indefinite articles in the dative" in text_cf:
                adj += CASE_EXACT_MATCH_BONUS + 0.008
        elif "1. what is the dative case?" in text_cf:
            adj += CASE_EXACT_MATCH_BONUS + 0.006

    if asks_acc and not asks_both:
        if "akkusativ" in title_cf or "accusative" in title_cf:
            adj += CASE_EXACT_MATCH_BONUS
        if ("dativ" in title_cf or "dative" in title_cf) and "akkusativ" not in title_cf:
            adj -= WRONG_CASE_PENALTY
        if re.search(r"lesson\s+(19|20|21)\b", title_cf):
            adj -= WRONG_CASE_PENALTY
        if "accusative_pronouns" in name_set and "personalpronomen im akkusativ" in title_cf:
            adj += CASE_EXACT_MATCH_BONUS + 0.008

    if asks_both:
        if ("dative" in text_cf or "dativ" in text_cf) and ("accusative" in text_cf or "akkusativ" in text_cf):
            adj += CASE_EXACT_MATCH_BONUS
        if "8. dative or accusative" in text_cf or "7. two-way prepositions" in text_cf:
            adj += CASE_EXACT_MATCH_BONUS

    # ── General personal pronoun preference ──
    if "personal_pronouns" in name_set and not (asks_dat or asks_acc):
        title_words = set(re.findall(r"\w+", title_cf))
        specialized = {"dativ", "dative", "akkusativ", "accusative", "possessiv", "possessive", "relativ", "relative"}
        if not (title_words & specialized):
            if title_words & {"personalpronomen", "pronouns", "pronoun"}:
                adj += GENERAL_PRONOUN_BONUS
            if re.search(r"\bich\b.{0,150}\bdu\b.{0,150}\b(er|sie|es)\b", text_cf, re.DOTALL):
                adj += PRONOUN_TABLE_BONUS
        elif not _explicit_pronoun_case(question):
            adj -= SPECIALIZED_PRONOUN_PENALTY

    return adj


def search(
    question: str,
    limit: int | None = None,
    char_budget: int | None = None,
) -> dict:
    limit = limit or settings.max_passages
    budget = char_budget or settings.context_chars

    names = concepts.detect(question)
    wants_exam = bool(EXAM_QUERY.search(question))

    keyword_ids = store.bm25(
        f"{question} {concepts.expansion(names)}",
        CANDIDATES,
    )

    similar, sim_source = vectors.search_with_meta(question, settings.vector_k)
    similarity = dict(similar)
    min_sim = vectors.min_similarity_for(sim_source)

    filtered_vec = [pid for pid, s in similar if s >= min_sim] if keyword_ids else [pid for pid, _ in similar]
    if not filtered_vec and similar:
        filtered_vec = [pid for pid, _ in similar[:5]]

    rrf_scores: dict[int, float] = defaultdict(float)
    for rank, pid in enumerate(keyword_ids):
        rrf_scores[pid] += 1.0 / (settings.rrf_k + rank + 1)
    for rank, pid in enumerate(filtered_vec):
        rrf_scores[pid] += settings.vector_weight / (settings.rrf_k + rank + 1)

    titled_index = _titled(settings.index_path)
    titled = {
        passage_id
        for name in names
        for passage_id in titled_index.get(name, [])
    }

    ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    for pid in sorted(titled - set(ids))[:CANDIDATES]:
        ids.append(pid)
        rrf_scores[pid] = 0.0
    ids = list(dict.fromkeys(ids))

    rows = store.passages(ids)
    rows_by_id = {row["id"]: row for row in rows}
    ordered_rows = [rows_by_id[pid] for pid in ids if pid in rows_by_id]

    scored = sorted(
        ordered_rows,
        key=lambda row: rrf_scores.get(row["id"], 0.0)
        + _score_adjustment(row, question, names, titled, similarity.get(row["id"]), min_sim, wants_exam),
        reverse=True,
    )

    # A general pronoun question must include a pronoun lesson, whatever the scores say.
    if "personal_pronouns" in names and not _explicit_pronoun_case(question):
        scored.sort(key=lambda row: "pronoun" not in row["title"].casefold())
        
    chosen = []
    per_source = defaultdict(int)
    used = 0

    for row in scored:
        if len(chosen) == limit:
            break
        if per_source[row["source"]] >= MAX_PER_SOURCE:
            continue

        row = dict(row)
        row["text"] = clean_display_text(row["text"])
        text_length = len(row["text"])

        if used + text_length > budget:
            if chosen:
                continue
            row["text"] = row["text"][:budget]
            text_length = len(row["text"])

        row["similarity"] = similarity.get(row["id"])
        row["similarity_source"] = sim_source
        row["low_similarity"] = (row["similarity"] is not None and row["similarity"] < min_sim)
        chosen.append(row)
        per_source[row["source"]] += 1
        used += text_length

    sims_present = [r["similarity"] for r in chosen if r["similarity"] is not None]
    best_sim = max(sims_present) if sims_present else None
    low_confidence = (best_sim is not None and best_sim < min_sim) or not chosen

    return {
        "concepts": names,
        "passages": chosen,
        "similarity_source": sim_source,
        "cosine_threshold": min_sim,
        "best_similarity": best_sim,
        "low_confidence": low_confidence,
    }
