import httpx

from backend.app.core.config import settings
from backend.app.tutor import budget, pipeline


def events(q, history=None):
    return list(pipeline.answer_sync(q, history))


def setup_function():
    budget.reset()


def teardown_function():
    budget.reset()


def test_unmeasured_machine_uses_the_configured_sizes():
    assert budget.context_chars() == settings.context_chars
    assert budget.answer_tokens() == settings.num_predict


def test_slow_cpu_gets_less_context_and_shorter_answers():
    budget.observe({"prompt_s": 20.0, "answer_tokens": 100, "tokens_per_s": 2.0}, prompt_chars=3000)   # 150 chars/s, 2 tok/s
    assert settings.min_context_chars <= budget.context_chars() < settings.context_chars
    assert settings.min_answer_tokens <= budget.answer_tokens() < settings.num_predict
    assert budget.answer_words() < 120


def test_fast_machine_keeps_full_size():
    budget.observe({"prompt_s": 1.0, "answer_tokens": 200, "tokens_per_s": 40.0}, prompt_chars=3000)
    assert budget.context_chars() == settings.context_chars and budget.answer_tokens() == settings.num_predict


def test_cache_hits_and_tiny_answers_are_ignored():
    budget.observe({"prompt_s": 0.02, "answer_tokens": 3, "tokens_per_s": 900.0}, prompt_chars=3000)
    assert "read_chars_per_s" not in budget.snapshot() and "write_tokens_per_s" not in budget.snapshot()


def test_adaptive_can_be_switched_off(monkeypatch):
    budget.observe({"prompt_s": 20.0, "answer_tokens": 100, "tokens_per_s": 2.0}, prompt_chars=3000)
    monkeypatch.setattr(settings, "adaptive", False)
    assert budget.context_chars() == settings.context_chars


def test_course_material_arrives_before_the_model_answers(fake_ollama):
    pipeline.clear_cache()
    evs = events("How do modal verbs work?")
    kinds = [e["type"] for e in evs]
    assert kinds.index("material") < kinds.index("token")
    assert "course material" in evs[kinds.index("material")]["text"]


def test_slow_machine_sends_smaller_prompt_and_asks_for_fewer_tokens(fake_ollama):
    pipeline.clear_cache()
    budget.observe({"prompt_s": 20.0, "answer_tokens": 100, "tokens_per_s": 2.0}, prompt_chars=3000)
    chars, tokens = budget.context_chars(), budget.answer_tokens()       # what this question should be sized to
    events("How do separable verbs work?")
    log = httpx.get(fake_ollama + "/_log").json()[-1]
    assert log["chars"] < chars + 600
    assert log["options"]["num_predict"] == tokens < settings.num_predict
