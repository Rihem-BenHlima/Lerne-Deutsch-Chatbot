
"""Stand-in Ollama server for tests without model downloads."""

import asyncio
import hashlib
import json
import re
import sys

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

app = FastAPI()
LOG = []

EMBED_DIMENSIONS = 1024


def fake_embedding(text):
    """Create a deterministic normalized vector with BGE-M3-compatible dimensions."""
    vector = [0.0] * EMBED_DIMENSIONS
    tokens = re.findall(r"\w+", text.lower())

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % EMBED_DIMENSIONS
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign

    norm = sum(x * x for x in vector) ** 0.5

    if norm:
        vector = [x / norm for x in vector]

    return vector


@app.get("/api/tags")
def tags():
    return {"models": [{"name": "qwen3:4b", "model": "qwen3:4b"}]}


@app.post("/api/embed")
async def embed(req: Request):
    body = await req.json()
    inputs = body.get("input", [])

    if isinstance(inputs, str):
        inputs = [inputs]

    embeddings = [fake_embedding(text) for text in inputs]

    return {
        "model": body.get("model", "bge-m3"),
        "embeddings": embeddings,
        "total_duration": 1000000,
        "load_duration": 100000,
        "prompt_eval_count": len(inputs),
    }


@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    msgs = body.get("messages", [])

    if not msgs or not body.get("stream"):
        return JSONResponse({
            "model": body["model"],
            "done": True,
            "message": {"role": "assistant", "content": ""},
            "load_duration": 2 * 10**9,
            "prompt_eval_count": 900,
            "prompt_eval_duration": 15 * 10**9,
            "eval_count": 120,
            "eval_duration": 20 * 10**9,
        })

    user = msgs[-1]["content"]
    entry = {
        "think": body.get("think"),
        "options": body.get("options"),
        "chars": len(user),
        "system": msgs[0]["content"][-10:],
        "has_question": "STUDENT'S QUESTION:" in user,
        "finished": False,
    }
    LOG.append(entry)

    words = (
        body.get("_reply")
        or "Here is a short answer. Ich heiße Anna. " * 4
    ).split(" ")

    async def gen():
        if "SLOWTEST" in user:
            await asyncio.sleep(5)

        for word in words:
            await asyncio.sleep(0.01)
            yield json.dumps({
                "model": body["model"],
                "message": {"role": "assistant", "content": word + " "},
                "done": False,
            }) + "\n"

        yield json.dumps({
            "model": body["model"],
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": len(user) // 3,
            "eval_count": len(words),
            "eval_duration": 10**9,
        }) + "\n"

        entry["finished"] = True

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/ps")
def ps():
    return {"models": [{"name": "qwen3:4b", "size": 100, "size_vram": 0}]}


@app.get("/_log")
def log():
    return LOG


if __name__ == "__main__":
    uvicorn.run(
        app,
        port=int(sys.argv[1]) if len(sys.argv) > 1 else 11434,
        log_level="warning",
    )
