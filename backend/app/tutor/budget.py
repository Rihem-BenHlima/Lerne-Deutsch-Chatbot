"""Adapt to the machine. On a CPU the two costs that matter are reading the prompt (before the first word) and
writing the answer. Both are measured from Ollama's own timings, and the next question's context and answer
length are sized so that the first word arrives within `first_word_target` seconds and the whole answer within
`answer_target`. A fast machine keeps the full size (settings.context_chars / num_predict); a slow one gets less
material and shorter answers instead of a long wait.

Speeds are smoothed (exponential average) so one odd sample does not swing the budget."""

from backend.app.core.config import settings

CHARS_PER_TOKEN = 3.5
QUESTION_OVERHEAD = 300       # characters of the prompt that are not course material (question, labels)
WORDS_PER_TOKEN = 0.47
_speed: dict[str, float] = {}


def _blend(name: str, value: float) -> None:
    _speed[name] = value if name not in _speed else 0.5 * _speed[name] + 0.5 * value


def reset() -> None:
    _speed.clear()


def observe_prefill(tokens: int | None, seconds: float | None) -> None:
    """From the warm-up call: how fast the model reads a prompt."""
    if tokens and seconds and seconds > 0.05:
        _blend("read_chars_per_s", tokens / seconds * CHARS_PER_TOKEN)


def observe(stats: dict, prompt_chars: int) -> None:
    """From a finished answer. Samples that look like prompt-cache hits (tiny read time) are ignored."""
    seconds = stats.get("prompt_s")
    if seconds and seconds >= 0.3:
        _blend("read_chars_per_s", prompt_chars / seconds)
    if (stats.get("answer_tokens") or 0) >= 20 and stats.get("tokens_per_s"):
        _blend("write_tokens_per_s", stats["tokens_per_s"])


def context_chars() -> int:
    if not settings.adaptive or "read_chars_per_s" not in _speed:
        return settings.context_chars
    wanted = _speed["read_chars_per_s"] * settings.first_word_target - QUESTION_OVERHEAD
    return int(max(settings.min_context_chars, min(settings.context_chars, wanted)))


def answer_tokens() -> int:
    if not settings.adaptive or "write_tokens_per_s" not in _speed:
        return settings.num_predict
    wanted = _speed["write_tokens_per_s"] * settings.answer_target
    return int(max(settings.min_answer_tokens, min(settings.num_predict, wanted)))


def answer_words() -> int:
    """Word limit told to the model, in steps of 20 so the system prompt (and Ollama's cache of it) rarely changes."""
    return max(40, round(answer_tokens() * WORDS_PER_TOKEN / 20) * 20)


def snapshot() -> dict:
    return {"context_chars": context_chars(), "answer_tokens": answer_tokens(),
            **{k: round(v, 1) for k, v in _speed.items()}}
