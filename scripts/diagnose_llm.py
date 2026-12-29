"""Where does the time go?  python scripts/diagnose_llm.py

Sends one realistic question straight to Ollama and reports how fast THIS machine loads the model,
reads the prompt and writes the answer. Run it when answers feel slow or stuck."""
import time

import _bootstrap
import httpx

_bootstrap.save_log("diagnose_llm.txt")

from backend.app.core.config import settings
from backend.app.llm import client
from backend.app.tutor import pipeline

plan = pipeline.plan("How do modal verbs work?", [])
body = {"model": settings.llm_model, "messages": client.prepare(plan.messages), "stream": False, "think": False,
        "keep_alive": settings.keep_alive, "options": client.options()}
host = settings.ollama_host
print(f"model {settings.llm_model} | num_ctx {settings.num_ctx} | prompt ~{sum(len(m['content']) for m in plan.messages) // 3} tokens\n")

try:
    httpx.get(host + "/api/tags", timeout=5).raise_for_status()
except Exception as error:
    raise SystemExit(f"Cannot reach Ollama at {host} ({error}). Start it with: ollama serve")

for label in ("first call (loads the model if it is not loaded)", "second call (what students normally get)"):
    start = time.perf_counter()
    try:
        r = httpx.post(host + "/api/chat", json=body, timeout=600)
        if r.status_code >= 400 and "think" in r.text.lower():
            r = httpx.post(host + "/api/chat", json={k: v for k, v in body.items() if k != "think"}, timeout=600)
        r.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise SystemExit(f"Ollama said: {error.response.text}")
    d, wall = r.json(), time.perf_counter() - start
    load, prompt_s, gen_s = (d.get(k, 0) / 1e9 for k in ("load_duration", "prompt_eval_duration", "eval_duration"))
    prompt_rate = d["prompt_eval_count"] / prompt_s if prompt_s else float("inf")
    gen_rate = d["eval_count"] / gen_s if gen_s else float("inf")
    print(f"{label}\n  model load      {load:6.1f} s\n  reading prompt  {prompt_s:6.1f} s  ({d['prompt_eval_count']} tokens, {prompt_rate:.0f} tokens/s)"
          f"\n  writing answer  {gen_s:6.1f} s  ({d['eval_count']} tokens, {gen_rate:.1f} tokens/s)\n  total           {wall:6.1f} s\n")

try:
    running = next(m for m in httpx.get(host + "/api/ps", timeout=5).json()["models"] if settings.llm_model in (m.get("name"), m.get("model")))
    gpu = 100 * running["size_vram"] // running["size"]
    print("Running on:", "GPU" if gpu >= 100 else "CPU" if gpu == 0 else f"{gpu}% GPU, the rest CPU (slow)", "\n")
except Exception:
    pass

print("Reading the verdict")
if prompt_rate < 60:
    print(f"  - Reading the prompt takes {prompt_s:.0f}s before the first word. Lower CONTEXT_CHARS (try 2000) or use a smaller model.")
if gen_rate < 8:
    print(f"  - {gen_rate:.1f} tokens/s is slow: an answer takes about {200 / gen_rate:.0f}s. Use a smaller LLM_MODEL (qwen3:1.7b) in backend/.env.")
if prompt_rate >= 60 and gen_rate >= 8:
    print("  - Speed is fine. If it still feels stuck, the problem is not the model: check the browser console and the server log.")
print("  - Other programs using the CPU/RAM (or a model that does not fit in RAM and swaps to disk) look exactly like 'stuck'.")
