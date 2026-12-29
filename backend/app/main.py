"""Run with: uvicorn backend.app.main:app --port 8000"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.config import ROOT, settings
from backend.app.llm import client
from backend.app.rag import retriever
from backend.app.tutor import intent, pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    intent.model()
    await asyncio.to_thread(retriever.search, "warm up")

    try:
        await pipeline.mcp_client.connect()
        logging.getLogger(__name__).info("Persistent local MCP connection established.")
    except Exception:
        logging.getLogger(__name__).warning(
            "MCP startup unavailable. The normal RAG pipeline remains available."
        )

    warm_up = asyncio.create_task(client.warm_up())
    try:
        yield
    finally:
        warm_up.cancel()
        try:
            await pipeline.mcp_client.close()
        except Exception:
            pass


app = FastAPI(title="German Tutor (A1–B1)", lifespan=lifespan)
app.include_router(router)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
