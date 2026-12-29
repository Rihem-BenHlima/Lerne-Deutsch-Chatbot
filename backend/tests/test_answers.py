"""Regression tests for wrong or cluttered answers seen in real sessions."""
import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.rag import clock, lookup, store
from backend.app.rag.corpus import phrase_hash
from backend.app.tutor import pipeline


# ── time: the model once answered "fünf nach halb zwölf = five after half past twelve" ──────────────────────────

@pytest.mark.parametrize("hour, minute, everyday", [
    (11, 35, "fünf nach halb zwölf"), (11, 30, "halb zwölf"), (7, 45, "Viertel vor acht"),
    (12, 25, "fünf vor halb eins"), (3, 0, "drei Uhr"), (1, 0, "ein Uhr"), (23, 5, "fünf nach elf"),
    (10, 20, "zwanzig nach zehn"), (4, 30, "halb fünf"),
])
def test_everyday_times(hour, minute, everyday):
    assert clock.informal(hour, minute) == everyday


@pytest.mark.parametrize("hour, minute, official", [
    (19, 45, "neunzehn Uhr fünfundvierzig"), (8, 5, "acht Uhr fünf"), (0, 10, "null Uhr zehn"),
    (21, 21, "einundzwanzig Uhr einundzwanzig"), (1, 45, "ein Uhr fünfundvierzig"), (15, 0, "fünfzehn Uhr"),
])
def test_official_times(hour, minute, official):
    assert clock.official(hour, minute) == official


def test_time_questions_are_answered_without_the_model():
    for q in ["How do I tell the time in German?", "Wie spät ist es?", "What time is it?"]:
        assert pipeline.plan(q, []).route == "lookup", q
    answer = lookup.direct_answer("How do I tell the time in German?")["answer"]
    assert "halb vier" in answer and "3:30" in answer


def test_a_specific_time_is_worked_out():
    answer = lookup.direct_answer("How do I say 11:35 in German?")["answer"]
    assert "fünf nach halb zwölf" in answer and "elf Uhr fünfunddreißig" in answer
    assert "kurz nach" in lookup.direct_answer("How do I say 11:32 in German?")["answer"]


def test_other_questions_are_not_taken_for_time_questions():
    for q in ["What does Zeit mean?", "How do I say 3 apples?", "Explain time expressions"]:
        assert clock.answer(q) is None, q


# ── exact table answers are never rewritten by the model ─────────────────────────────────────────────────────

def _events(question, tool_text, monkeypatch):
    async def call_tool(name, arguments):
        return SimpleNamespace(content=[SimpleNamespace(text=tool_text)])
    monkeypatch.setattr(pipeline.mcp_client, "call_tool", call_tool)
    monkeypatch.setattr(pipeline.mcp_router, "select_tool",
                        lambda q: {"name": "lookup_german_word", "arguments": {"word": "Haus"}})

    async def run():
        return [e async for e in pipeline.answer(question, [])]
    return asyncio.run(run())


def test_vocabulary_tool_answer_is_shown_as_is_with_its_source(monkeypatch):
    events = _events("What does Haus mean?", "**das Haus** (plural: Häuser) = house\nSource: Course vocabulary (Module 7)", monkeypatch)
    kinds = [e["type"] for e in events]
    assert kinds == ["meta", "token", "done"]                       # no model call
    assert events[1]["text"] == "**das Haus** (plural: Häuser) = house"
    assert events[0]["sources"] == [{"title": "Course vocabulary (Module 7)"}]


def test_tool_that_finds_nothing_falls_back_to_the_normal_pipeline(monkeypatch):
    events = _events("What does Xyzzy mean?", "No vocabulary entry found for 'Xyzzy'.", monkeypatch)
    assert "No vocabulary entry" not in "".join(e.get("text", "") for e in events if e["type"] == "token")


def test_split_source():
    assert pipeline._split_source("body line\nSource: Tatoeba") == ("body line", "Tatoeba")
    assert pipeline._split_source("just text") == ("just text", "")


# ── terminal: the raw lesson must not be printed or remembered ───────────────────────────────────────────────

def test_terminal_does_not_print_or_remember_the_material_panel(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location("ask_script", path / "ask.py")
    ask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ask)

    async def fake_answer(question, history):
        yield {"type": "meta", "route": "llm", "sources": []}
        yield {"type": "material", "text": "RAW LESSON TEXT"}
        yield {"type": "token", "text": "The real answer."}
    monkeypatch.setattr(ask.pipeline, "answer", fake_answer)
    history = []
    asyncio.run(ask.ask_question("q", history))
    printed = capsys.readouterr().out
    assert "RAW LESSON TEXT" not in printed and "The real answer." in printed
    assert history[-1] == {"role": "assistant", "content": "The real answer."}


# ── smaller index: hashed keys and a search table that reads its text from `pairs` ───────────────────────────

def test_phrase_lookup_still_works_with_hashed_keys():
    rows = store.query("SELECT german, english FROM pairs LIMIT 1")
    assert rows, "Expected example pairs in index.db"
    german, english = rows[0]
    assert german in lookup._pairs("english_key", "german", english)
    assert english in lookup._pairs("german_key", "english", german)
    assert lookup._pairs("german_key", "english", "zzz qqq not a sentence") == []


def test_example_sentences_are_found_through_the_external_content_index():
    found = store.examples("Hund", 3)
    assert found and all(isinstance(g, str) and isinstance(e, str) for g, e in found)
    assert phrase_hash("Ein Hund!") == phrase_hash("ein hund")


def test_an_index_from_another_version_is_refused_with_a_clear_message(tmp_path, monkeypatch):
    import sqlite3

    from backend.app.core.config import settings
    old = tmp_path / "old.db"
    sqlite3.connect(old).execute("CREATE TABLE pairs(a)").connection.commit()    # user_version 0 = an old build
    monkeypatch.setattr(settings, "index_path", old)
    with pytest.raises(RuntimeError, match="build_index.py"):
        store.query("SELECT 1")
