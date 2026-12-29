from backend.app.llm.prompts.system import SYSTEM_PROMPT
from backend.app.rag import lookup
from backend.app.tutor import pipeline


def test_pronoun_table_is_complete_and_correct():
    answer = lookup.direct_answer("Explain German personal pronouns.")["answer"]
    for form in ["ich", "mich", "mir", "ihn", "ihm", "ihr", "es", "uns", "euch", "ihnen", "Ihnen"]:
        assert form in answer, form
    assert "| it | es | es | ihm |" in answer
    assert "| he | er | ihn | ihm |" in answer
    assert "| they | sie | sie | ihnen |" in answer


def test_general_pronoun_questions_are_answered_without_the_model():
    for q in ["Explain German personal pronouns.", "What are the pronouns in German?", "Personalpronomen"]:
        assert lookup.direct_answer(q) is not None, q
    assert pipeline.plan("Explain German personal pronouns.", []).route == "lookup"


def test_other_pronoun_kinds_and_long_questions_go_to_the_model():
    assert lookup.direct_answer("Explain possessive pronouns.") is None
    assert lookup.direct_answer("Explain reflexive pronouns in German") is None
    assert lookup.direct_answer("Why does my teacher say ihr in this sentence and is that the dative pronoun or not?") is None


def test_prompt_rules_are_present():
    for rule in ["include every form", "Never leave one out", "Never say which case",
                 "Do not add notes or disclaimers about sources"]:
        assert rule in SYSTEM_PROMPT, rule
