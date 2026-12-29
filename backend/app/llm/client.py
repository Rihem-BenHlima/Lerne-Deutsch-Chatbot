"""Streaming Ollama client on plain httpx.

Async on purpose: when the browser tab closes (or the user presses Stop) the request task is
cancelled, the connection closes, and Ollama stops generating. A blocking client cannot do that,
so abandoned questions kept the model busy while the next question waited behind them."""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

import httpx

from backend.app.core.config import settings
from backend.app.llm.prompts.system import system_prompt
from backend.app.tutor import budget

logger = logging.getLogger(__name__)

_send_think = True      # turned off for good if the Ollama server rejects the `think` field


class LLMError(RuntimeError):
    """A failure with a message that is safe and useful to show to the student."""


def options(num_predict: int | None = None) -> dict:
    """num_ctx and num_thread must stay the same between calls: Ollama reloads the model when they change."""
    found = {"num_ctx": settings.num_ctx, "num_predict": num_predict or settings.num_predict,
             "temperature": settings.temperature}
    if settings.num_thread:
        found["num_thread"] = settings.num_thread
    return found


def prepare(messages: list[dict]) -> list[dict]:
    """qwen3 starts with a hidden reasoning phase unless told not to; on CPU that is minutes of silence."""
    if not settings.llm_model.startswith("qwen3"):
        return messages
    return [{**m, "content": m["content"] + " /no_think"} if i == 0 and m["role"] == "system" else m
            for i, m in enumerate(messages)]


def _http(timeout: float | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=settings.ollama_host,
                             timeout=httpx.Timeout(timeout or settings.llm_timeout, connect=5.0))


def _detail(body: str, status: int) -> str:
    try:
        return json.loads(body).get("error") or body
    except ValueError:
        return body or f"HTTP {status}"


class _ThinkFilter:
    """Drops a leading <think>...</think> block if the server did not already separate it."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buffer, self.state = "", "start"

    def feed(self, text: str) -> str:
        self.buffer += text
        while True:
            if self.state == "start":
                head = self.buffer.lstrip()
                if len(head) < len(self.OPEN) and self.OPEN.startswith(head):
                    return ""                              # could still turn into <think>
                if head.startswith(self.OPEN):
                    self.buffer, self.state = head[len(self.OPEN):], "inside"
                else:
                    self.buffer, self.state = head, "text"
            elif self.state == "inside":
                end = self.buffer.find(self.CLOSE)
                if end < 0:
                    self.buffer = self.buffer[-(len(self.CLOSE) - 1):]
                    return ""
                self.buffer, self.state = self.buffer[end + len(self.CLOSE):].lstrip(), "text"
            else:
                out, self.buffer = self.buffer, ""
                return out

    def flush(self) -> str:
        return self.buffer if self.state == "start" else ""


@asynccontextmanager
async def _chat(http: httpx.AsyncClient, body: dict):
    """Open the streaming response; retry once without `think` if the server does not know it."""
    global _send_think
    for attempt in (1, 2):
        payload = body if _send_think else {k: v for k, v in body.items() if k != "think"}
        response = await http.send(http.build_request("POST", "/api/chat", json=payload), stream=True)
        try:
            if response.status_code >= 400:
                detail = _detail((await response.aread()).decode(errors="replace"), response.status_code)
                if attempt == 1 and _send_think and "think" in detail.lower():
                    _send_think = False
                    continue
                if response.status_code == 404:
                    raise LLMError(f"Model '{settings.llm_model}' is not installed. Run: ollama pull {settings.llm_model}")
                raise LLMError(f"Ollama error: {detail}")
            yield response
            return
        finally:
            await response.aclose()


def _collect(stats: dict, part: dict) -> None:
    stats["prompt_tokens"] = part.get("prompt_eval_count")
    stats["answer_tokens"] = part.get("eval_count")
    if part.get("eval_count") and part.get("eval_duration"):
        stats["tokens_per_s"] = round(part["eval_count"] / (part["eval_duration"] / 1e9), 1)
    if part.get("prompt_eval_duration"):
        stats["prompt_s"] = round(part["prompt_eval_duration"] / 1e9, 2)
    if part.get("load_duration") and part["load_duration"] > 5e8:
        stats["model_load_s"] = round(part["load_duration"] / 1e9, 2)
    if part.get("done_reason") == "length":
        stats["cut_off"] = True


async def stream(messages: list[dict], stats: dict | None = None, num_predict: int | None = None) -> AsyncIterator[str]:
    """Yield answer text as it is generated. Fills `stats` with timing numbers."""
    stats = {} if stats is None else stats
    started = time.perf_counter()
    body = {"model": settings.llm_model, "messages": prepare(messages), "stream": True, "think": False,
            "keep_alive": settings.keep_alive, "options": options(num_predict)}
    visible = _ThinkFilter()
    try:
        async with _http() as http, _chat(http, body) as response:
            async with aclosing(response.aiter_lines()) as lines:
                async for line in lines:
                    if not line:
                        continue
                    part = json.loads(line)
                    if part.get("error"):
                        raise LLMError(f"Ollama error: {part['error']}")
                    if text := visible.feed((part.get("message") or {}).get("content") or ""):
                        stats.setdefault("first_token_s", round(time.perf_counter() - started, 2))
                        yield text
                    if part.get("done"):
                        _collect(stats, part)
                        break
                    if time.perf_counter() - started > settings.llm_max_seconds:
                        stats["cut_off"] = stats["timed_out"] = True
                        break
        if text := visible.flush():
            yield text
    except httpx.ConnectError:
        raise LLMError(f"Cannot reach Ollama at {settings.ollama_host}. Start it with: ollama serve") from None
    except httpx.TimeoutException:
        raise LLMError(f"The model sent nothing for {settings.llm_timeout:.0f}s. It is probably too big for this "
                       "machine: set a smaller LLM_MODEL (for example qwen3:1.7b) and run "
                       "python scripts/diagnose_llm.py") from None


async def status() -> dict:
    wanted = settings.llm_model
    try:
        async with _http(5) as http:
            names = [m.get("name") or m.get("model") for m in (await http.get("/api/tags")).json()["models"]]
            try:
                running = (await http.get("/api/ps")).json().get("models", [])
            except Exception:                              # older Ollama has no /api/ps
                running = []
    except Exception as error:
        return {"ollama": False, "model_ready": False, "error": str(error) or type(error).__name__}
    info = {"ollama": True, "model_ready": wanted in names or f"{wanted}:latest" in names, "models": names}
    if loaded := next((m for m in running if (m.get("name") or m.get("model")) in (wanted, f"{wanted}:latest")), None):
        info["loaded"] = True
        if loaded.get("size"):
            info["gpu_percent"] = round(100 * loaded.get("size_vram", 0) / loaded["size"])
    return info


async def warm_up() -> None:
    """Load the model and prime its prompt cache with the system prompt, so the first question does not
    pay for either. Uses the same options as real questions: different ones would force a reload."""
    body = {"model": settings.llm_model, "stream": False, "think": False, "keep_alive": settings.keep_alive,
            "messages": prepare([{"role": "system", "content": system_prompt(budget.answer_words())}, {"role": "user", "content": "Hallo"}]),
            "options": {**options(), "num_predict": 1}}
    try:
        async with _http(300) as http:
            response = await http.post("/api/chat", json=body)
            if response.status_code >= 400 and "think" in response.text.lower():
                response = await http.post("/api/chat", json={k: v for k, v in body.items() if k != "think"})
            response.raise_for_status()
            done = response.json()
            budget.observe_prefill(done.get("prompt_eval_count"), (done.get("prompt_eval_duration") or 0) / 1e9)
        logger.info("Model %s is loaded. Budget: %s", settings.llm_model, budget.snapshot())
    except Exception as error:
        logger.warning("Could not preload %s: %s", settings.llm_model, error or type(error).__name__)
