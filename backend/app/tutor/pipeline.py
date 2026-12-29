"""One question in, a stream of events out. Used by both the API and the CLI (CEFR A1-B2).

    plan()    everything that needs no language model (guardrails, cache, lookup, scope, retrieval): ~5 ms
    answer()  plan(), then stream the model's answer (async, cancellable)
"""

import asyncio
import logging
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing
from dataclasses import dataclass, field
from threading import Lock

from backend.app.core.config import settings
from backend.app.llm import client
from backend.app.llm.prompts.system import build_user_prompt, normalize_level, system_prompt
from backend.app.mcp import router as mcp_router
from backend.app.rag import lookup, retriever, store
from backend.app.tutor import budget, intent
from backend.app.tutor.guardrails import REFUSAL_MESSAGES, check_question, normalize_question

logger = logging.getLogger(__name__)

# Lazy proxy so importing pipeline / running plan() or answer_sync() works even if `mcp` is not installed.
_mcp_client_override = None


class _LazyMCPClient:
    def _real(self):
        if _mcp_client_override is not None:
            return _mcp_client_override
        from backend.app.mcp.client import mcp_client as real_client
        return real_client

    async def call_tool(self, name: str, arguments: dict):
        return await self._real().call_tool(name, arguments)

    async def connect(self):
        return await self._real().connect()

    async def close(self):
        return await self._real().close()


mcp_client = _LazyMCPClient()

SCOPE_MESSAGE = (
    "I can help with German from CEFR A1 to B1: grammar, vocabulary, connectors, "
    "pronunciation, writing, and exam practice. Try: “What is the difference between obwohl and trotzdem?”"
)

FOLLOW_UP = re.compile(
    r"\b(that|it|this|those|them|again|more|another|other one|simpler|why|example)\b|"
    r"\b(das|nochmal|noch|mehr|weitere|warum|beispiel)\b",
    re.IGNORECASE,
)
QUOTED = re.compile(r"[\"'“„‘]([^\"'“”‘’]{2,40})[\"'“”’]")

_gates: dict = {}
DIRECT_TOOLS = {"lookup_german_word", "conjugate_verb"}


def _split_source(tool_text: str) -> tuple[str, str]:
    body, _, source = tool_text.rpartition("\nSource:")
    return (body.strip(), source.strip()) if body else (tool_text.strip(), "")


def _gate_state() -> list:
    loop = asyncio.get_running_loop()
    if loop not in _gates:
        _gates.clear()
        _gates[loop] = [asyncio.Semaphore(settings.max_concurrent), 0]
    return _gates[loop]


def _fallback_text(passages: list[dict]) -> str:
    if not passages:
        return ""
    best = passages[0]
    return f"Here is the most relevant part of your course material ({best['title']}):\n\n{best['text'][:700].strip()}"


CACHE_SIZE = 200
_cache: OrderedDict[tuple, dict] = OrderedDict()
_cache_lock = Lock()


def _cache_get(key):
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
        return _cache.get(key)


def _cache_put(key, value):
    with _cache_lock:
        _cache[key] = value
        _cache.move_to_end(key)
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)


def clear_cache():
    with _cache_lock:
        _cache.clear()


def is_follow_up(question: str, history: list[dict]) -> bool:
    return bool(history) and len(question.split()) <= 8 and bool(FOLLOW_UP.search(question))


@dataclass
class Plan:
    route: str                       # refused | cache | lookup | out_of_scope | mcp | llm
    text: str = ""
    sources: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    concepts: list = field(default_factory=list)
    retrieval_s: float = 0.0
    cache_key: tuple | None = None
    fallback: str = ""
    num_predict: int = 0
    mcp_tool: str = ""
    mcp_arguments: dict = field(default_factory=dict)
    similarity_source: str = ""
    cosine_threshold: float | None = None
    best_similarity: float | None = None
    low_confidence: bool = False
    level: str = "A1-B1"
    memory_used: int = 0


def plan(
    question: str,
    history: list[dict],
    use_mcp: bool = True,
    level: str | None = None,
    memory: list[dict] | None = None,
) -> Plan:
    """Decide how to answer. Never calls the language model."""
    lvl = normalize_level(level)
    if refusal := check_question(question):
        return Plan("refused", refusal, level=lvl)
    question = normalize_question(question)
    follow_up = is_follow_up(question, history)

    mem_items = memory or []
    key = None if (follow_up or mem_items) else (question.lower(), settings.llm_model, lvl)
    if key and (hit := _cache_get(key)):
        return Plan("cache", hit["text"], hit["sources"], level=lvl)

    if not follow_up:
        label = intent.classify(question)
        if label == "INJECTION":
            return Plan("refused", REFUSAL_MESSAGES["injection"], level=lvl)
        if label == "OUT_OF_SCOPE":
            return Plan("out_of_scope", SCOPE_MESSAGE, level=lvl)
        if use_mcp:
            selected = mcp_router.select_tool(question)
            if selected:
                return Plan(
                    "mcp",
                    mcp_tool=selected["name"],
                    mcp_arguments=selected["arguments"],
                    level=lvl,
                )
        if fact := lookup.direct_answer(question):
            return Plan("lookup", fact["answer"], [{"title": fact["source"]}], level=lvl)

    search_text = question
    if follow_up:
        previous = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
        search_text = f"{previous} {question}"

    started = time.perf_counter()
    found = retriever.search(search_text, char_budget=budget.context_chars())
    quoted = QUOTED.findall(question)
    examples = store.examples(quoted[0], 3) if quoted else []
    retrieval_s = round(time.perf_counter() - started, 3)

    messages = [{"role": "system", "content": system_prompt(budget.answer_words(), lvl)}]
    if follow_up:
        messages += [{"role": h["role"], "content": str(h.get("content", ""))[:600]} for h in history[-2:]]
    messages.append({"role": "user", "content": build_user_prompt(question, found["passages"], examples, lvl, mem_items)})

    sources = [
        {
            "title": p["title"],
            "page": p["page"],
            "similarity": p.get("similarity"),
            "low_similarity": p.get("low_similarity", False),
        }
        for p in found["passages"]
    ]
    return Plan(
        "llm",
        sources=sources,
        messages=messages,
        concepts=found["concepts"],
        retrieval_s=retrieval_s,
        cache_key=key,
        fallback=_fallback_text(found["passages"]),
        num_predict=budget.answer_tokens(),
        similarity_source=found.get("similarity_source", ""),
        cosine_threshold=found.get("cosine_threshold"),
        best_similarity=found.get("best_similarity"),
        low_confidence=found.get("low_confidence", False),
        level=lvl,
        memory_used=len(mem_items),
    )


async def answer(
    question: str,
    history: list[dict] | None = None,
    use_mcp: bool = True,
    level: str | None = None,
    memory: list[dict] | None = None,
) -> AsyncIterator[dict]:
    """Events: meta (route, sources, cosine info), [material], [queued], token..., done or error."""
    started = time.perf_counter()
    history = [h for h in (history or []) if h.get("role") in ("user", "assistant")][-4:]

    def done(**extra):
        return {"type": "done", "total_s": round(time.perf_counter() - started, 3), **extra}

    decision = await asyncio.to_thread(plan, question, history, use_mcp, level, memory)
    display_route = decision.route
    mcp_s = 0.0

    if decision.route == "mcp":
        mcp_started = time.perf_counter()
        try:
            tool_result = await mcp_client.call_tool(decision.mcp_tool, decision.mcp_arguments)
            tool_text = "\n".join(
                item.text for item in tool_result.content if hasattr(item, "text") and item.text
            ).strip()
            if not tool_text:
                raise RuntimeError("The MCP tool returned no text.")
        except Exception as error:
            mcp_s = round(time.perf_counter() - mcp_started, 3)
            logger.warning("MCP tool %s failed; falling back to normal pipeline: %s", decision.mcp_tool, error)
            decision = await asyncio.to_thread(plan, question, history, False, level, memory)
            display_route = decision.route
        else:
            mcp_s = round(time.perf_counter() - mcp_started, 3)
            tool_name = decision.mcp_tool
            if tool_name in DIRECT_TOOLS:
                answer_text, source = _split_source(tool_text)
                if answer_text and not answer_text.startswith("No "):
                    yield {"type": "meta", "route": "mcp", "sources": [{"title": source or f"MCP: {tool_name}"}],
                           "mcp_s": mcp_s, "level": decision.level}
                    yield {"type": "token", "text": answer_text}
                    yield done(mcp_s=mcp_s)
                    return
                decision = await asyncio.to_thread(plan, question, history, False, level, memory)
                display_route = decision.route

            if decision.route == "mcp":
                messages = [{"role": "system", "content": system_prompt(budget.answer_words(), decision.level)}]
                if history:
                    messages += [{"role": h["role"], "content": str(h.get("content", ""))[:600]} for h in history[-2:]]
                messages.append({
                    "role": "user",
                    "content": build_user_prompt(
                        question,
                        [{"title": f"MCP: {tool_name}", "text": tool_text}],
                        (),
                        decision.level,
                        memory or [],
                    ),
                })
                decision.route = "llm"
                decision.messages = messages
                decision.sources = [{"title": f"MCP: {tool_name}"}]
                decision.concepts = []
                decision.retrieval_s = 0.0
                decision.cache_key = (question.lower(), settings.llm_model, decision.level) if not (history or memory) else None
                decision.fallback = f"Here is the course material found by {tool_name}:\n\n{tool_text[:700].strip()}"
                decision.num_predict = budget.answer_tokens()
                decision.memory_used = len(memory or [])
                display_route = "mcp"

    if decision.route != "llm":
        yield {"type": "meta", "route": display_route, "sources": decision.sources, "level": decision.level, "memory_used": 0}
        yield {"type": "token", "text": decision.text}
        yield done()
        return

    yield {
        "type": "meta",
        "route": display_route,
        "sources": decision.sources,
        "concepts": decision.concepts,
        "retrieval_s": decision.retrieval_s,
        "mcp_s": mcp_s,
        "level": decision.level,
        "similarity_source": decision.similarity_source,
        "cosine_threshold": decision.cosine_threshold,
        "best_similarity": decision.best_similarity,
        "low_confidence": decision.low_confidence,
        "memory_used": decision.memory_used,
    }

    if decision.fallback:
        yield {"type": "material", "text": decision.fallback}

    gate, stats, parts = _gate_state(), {}, []
    semaphore = gate[0]
    queued = semaphore.locked()
    if queued:
        gate[1] += 1
        yield {"type": "queued", "ahead": gate[1]}
    try:
        await semaphore.acquire()
    finally:
        if queued:
            gate[1] -= 1
    try:
        stream = client.stream(decision.messages, stats, decision.num_predict)
        async with aclosing(stream) as token_stream:
            async for text in token_stream:
                parts.append(text)
                yield {"type": "token", "text": text}
    except Exception as error:
        if isinstance(error, client.LLMError):
            message = str(error)
        else:
            logger.exception("Generation failed")
            message = "Something went wrong while generating the answer. Please try again."
        yield {"type": "error", "message": message}
        if decision.fallback and not parts:
            yield {"type": "token", "text": decision.fallback}
        yield done(retrieval_s=decision.retrieval_s, mcp_s=mcp_s)
        return
    finally:
        semaphore.release()

    budget.observe(stats, len(decision.messages[-1]["content"]))
    text = "".join(parts).strip()
    if not text:
        yield {"type": "error", "message": "The model returned an empty answer. Please try again."}
    elif decision.cache_key and not stats.get("cut_off"):
        _cache_put(decision.cache_key, {"text": text, "sources": decision.sources})
    yield done(retrieval_s=decision.retrieval_s, mcp_s=mcp_s, **stats)


def answer_sync(question: str, history: list[dict] | None = None, level: str | None = None) -> Iterator[dict]:
    """Blocking version of answer() for scripts and tests."""
    loop = asyncio.new_event_loop()
    events = answer(question, history, use_mcp=False, level=level)
    try:
        while True:
            try:
                yield loop.run_until_complete(events.__anext__())
            except StopAsyncIteration:
                return
    finally:
        loop.run_until_complete(events.aclose())
        loop.close()
