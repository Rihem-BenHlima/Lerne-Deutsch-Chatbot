import asyncio
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from backend.app.api.limits import rate_limit
from backend.app.core.config import settings
from backend.app.llm import client
from backend.app.rag import vectors
from backend.app.spelling import alphabet, speech
from backend.app.tutor import budget, chats, pipeline

router = APIRouter(prefix="/api")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    level: Literal["A1", "A2", "B1", "B2", "A1-B2"] | None = None
    chat_id: str | None = Field(default=None, max_length=64)
    use_memory: bool = False


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.get("/chats")
async def list_chats(q: str = Query(default="", max_length=120)):
    items = await asyncio.to_thread(chats.list_chats, 60, q)
    return {"chats": items}


@router.post("/chats")
async def create_chat():
    return await asyncio.to_thread(chats.create_chat, "New conversation")


@router.get("/chats/{chat_id}")
async def get_chat(chat_id: str):
    item = await asyncio.to_thread(chats.get_chat, chat_id)
    if not item:
        raise HTTPException(status_code=404, detail="Chat not found")
    return item


@router.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str):
    ok = await asyncio.to_thread(chats.delete_chat, chat_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"deleted": True, "id": chat_id}


@router.delete("/chats")
async def clear_chats():
    count = await asyncio.to_thread(chats.clear_all_chats)
    return {"deleted_count": count}


@router.post("/chat", dependencies=[Depends(rate_limit)])
async def chat(body: ChatRequest, request: Request):
    """Server-sent events: meta, [material], [queued], token..., done.

    Persists turns locally to `storage/chats.db` and supports opt-in cross-chat memory."""
    history = [t.model_dump() for t in body.history]
    chat_record = await asyncio.to_thread(chats.ensure_chat, body.chat_id, body.question)
    active_chat_id = chat_record["id"]

    # Persist user message immediately so history survives refresh/stop.
    await asyncio.to_thread(
        chats.append_message,
        active_chat_id,
        "user",
        body.question.strip(),
        {},
        body.question.strip(),
    )

    recalled_memory = []
    if body.use_memory:
        recalled_memory = await asyncio.to_thread(
            chats.recall_memory,
            body.question,
            active_chat_id,
            3,
            settings.memory_max_chars,
        )

    async def events():
        queue: asyncio.Queue = asyncio.Queue()

        async def produce():
            assistant_parts: list[str] = []
            saved_meta: dict = {}
            try:
                async for event in pipeline.answer(
                    body.question,
                    history,
                    level=body.level,
                    memory=recalled_memory,
                ):
                    if event.get("type") == "meta":
                        event = {**event, "chat_id": active_chat_id, "chat_title": chats.make_title(body.question)}
                        saved_meta = {
                            "route": event.get("route"),
                            "sources": event.get("sources", []),
                            "low_confidence": event.get("low_confidence", False),
                            "cosine_threshold": event.get("cosine_threshold"),
                            "memory_used": event.get("memory_used", 0),
                        }
                    elif event.get("type") == "token":
                        assistant_parts.append(event.get("text", ""))
                    elif event.get("type") == "done":
                        if "total_s" in event:
                            saved_meta["total_s"] = event["total_s"]
                    await queue.put(event)
            except FileNotFoundError as error:
                await queue.put({"type": "error", "message": str(error)})
            finally:
                full_text = "".join(assistant_parts).strip()
                if full_text:
                    await asyncio.to_thread(
                        chats.append_message,
                        active_chat_id,
                        "assistant",
                        full_text,
                        saved_meta,
                    )
                await queue.put(None)

        task = asyncio.create_task(produce())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    yield ": waiting\n\n"
                    continue
                if event is None:
                    return
                yield _sse(event)
        finally:
            task.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/speak")
async def speak(body: SpeakRequest):
    """Offline German pronunciation (Piper TTS, WAV bytes)."""
    try:
        wav_bytes = await speech.synthesize_wav_bytes(body.text)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(content=wav_bytes, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.post("/spell")
async def spell(body: SpeakRequest):
    """Letter-by-letter German spelling (supports ß → ẞ / Eszett)."""
    cleaned = body.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Please enter a German word or phrase.")
    # Keep letters and spaces only for the spelling chips; return empty list for long sentences.
    letters_only = " ".join(cleaned.split())
    if len(letters_only) > 28 or not all(ch == " " or ch.replace("ß", "ẞ").upper() in alphabet.GERMAN_ALPHABET for ch in letters_only):
        return {"text": cleaned, "letters": []}
    return {"text": cleaned, "letters": alphabet.spell_word(letters_only)}


@router.get("/health")
async def health():
    return {
        "index": settings.index_path.exists(),
        "chats_db": settings.chats_db_path.exists(),
        "tts_ready": speech.voice_available(),
        "tts_voice": speech.DEFAULT_VOICE,
        "en_tts_ready": speech.voice_available(speech.EN_VOICE),
        "en_tts_voice": speech.EN_VOICE,
        "model": settings.llm_model,
        "cefr_range": f"A1–{settings.max_cefr_level}",
        "embed_backend": settings.embed_backend,
        "embed_model": settings.embed_model,
        "vector_search": settings.vector_search,
        "vector_available": vectors.available(),
        "local_vector_fallback": settings.local_vector_fallback,
        "cosine_threshold": settings.cosine_min_similarity if settings.embed_backend == "ollama" else settings.local_cosine_min_similarity,
        "budget": budget.snapshot(),
        **await client.status(),
    }
