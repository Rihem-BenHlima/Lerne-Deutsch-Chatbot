"""Real-model speed and quality check. Run on the machine that has Ollama + your model:

    python evaluation/benchmark.py

Reports, per question: route, time to first word, total time, tokens/second, and
whether any German sentence in the answer is missing from the course data."""
import asyncio, json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from backend.app.core.config import settings
from backend.app.llm import client
from backend.app.rag import store
from backend.app.rag.corpus import phrase_key
from backend.app.tutor import pipeline

QUESTIONS = ["How do I introduce myself in German?", "Explain personal pronouns.", "How do modal verbs work?",
             "What is the accusative case?", "How do I tell the time?", "How do I order food in a restaurant?",
             "What is the Perfekt?", "How do separable verbs work?", "What is the plural of Tochter?",
             "How do you conjugate sein?", "What is the capital of Japan?"]

print(f"model={settings.llm_model} ctx={settings.num_ctx} max_tokens={settings.num_predict}", asyncio.run(client.status()))
asyncio.run(client.warm_up())
rows = []
for q in QUESTIONS:
    pipeline.clear_cache()
    text, meta, done = "", {}, {}
    for e in pipeline.answer_sync(q):
        if e["type"] == "meta": meta = e
        elif e["type"] == "token": text += e["text"]
        elif e["type"] == "done": done = e
        elif e["type"] == "error": text = "ERROR: " + e["message"]
    # German sentences the model wrote that appear nowhere in the course data (rough hallucination signal)
    german = re.findall(r"\b([A-ZÄÖÜ][a-zäöüß]+(?: [a-zäöüßA-ZÄÖÜ]+){2,8}[.!?])", text)
    unseen = [g for g in german if not store.query(
        "SELECT 1 FROM passages_fts WHERE passages_fts MATCH ? LIMIT 1", (store.fts_query(g, " AND ") or '"zzz"',))]
    rows.append({"q": q, "route": meta.get("route"), "first_s": done.get("first_token_s"), "total_s": done.get("total_s"),
                 "tok_s": done.get("tokens_per_s"), "prompt_s": done.get("prompt_s"), "prompt_tok": done.get("prompt_tokens"),
                 "answer_tok": done.get("answer_tokens"), "cut_off": done.get("cut_off", False), "unverified_german": unseen})
    print(f"{rows[-1]['route']:13} first={rows[-1]['first_s']} total={rows[-1]['total_s']}s tok/s={rows[-1]['tok_s']} "
          f"prompt={rows[-1]['prompt_tok']}tok/{rows[-1]['prompt_s']}s | {q}")
llm = [r for r in rows if r["route"] == "llm" and r["total_s"]]
if llm:
    print(f"\nLLM answers: median total {sorted(r['total_s'] for r in llm)[len(llm)//2]}s, "
          f"cut off {sum(r['cut_off'] for r in llm)}/{len(llm)}")
(ROOT / "evaluation/results/benchmark.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
