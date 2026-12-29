"""Stage-level latency + cold start + memory. Everything non-LLM."""
import json, os, random, statistics as st, sys, time, resource
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT/"evaluation/independent")]
import warnings; warnings.filterwarnings("ignore")
T0 = time.perf_counter()
from backend.app.rag import retriever, store, lookup, concepts
from backend.app.tutor import intent, guardrails
from backend.app.llm.prompts.system import build_user_prompt
t_import = time.perf_counter() - T0
def tm(fn, *a):
    t = time.perf_counter(); r = fn(*a); return (time.perf_counter() - t) * 1000, r
cold = {"python imports (ms)": round(t_import * 1000)}
cold["intent model train (ms)"] = round(tm(intent.model)[0])
cold["first retrieval, cold page cache (ms)"] = round(tm(retriever.search, "How do I introduce myself?")[0], 1)
cold["second retrieval (ms)"] = round(tm(retriever.search, "How do I tell the time?")[0], 1)
cold["first intent.classify (ms)"] = round(tm(intent.classify, "How do I tell the time?")[0], 1)
cold["RSS after warm-up (MB)"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
cold["total cold start to first answer-ready (s)"] = round(time.perf_counter() - T0, 2)

from gold_set import G
qs = [g[2] for g in G if not isinstance(g[3], tuple)]
rnd = random.Random(1)
# 600 samples: gold questions x variants (so nothing is a repeat of the exact same string)
variants = lambda q: [q, q.lower(), q + " Please keep it simple.", "hi, " + q, q.replace("I ", "we ")]
pool = [v for q in qs for v in variants(q)]; rnd.shuffle(pool); pool = pool[:600]

S = {k: [] for k in ["guardrails", "lookup", "intent", "retrieval", "prompt_build", "examples(quoted)", "total non-LLM"]}
for q in pool:
    a, _ = tm(guardrails.check_question, q); S["guardrails"].append(a)
    b, _ = tm(lookup.direct_answer, q); S["lookup"].append(b)
    c, _ = tm(intent.classify, q); S["intent"].append(c)
    d, r = tm(retriever.search, q); S["retrieval"].append(d)
    e, _ = tm(build_user_prompt, q, r["passages"]); S["prompt_build"].append(e)
    S["total non-LLM"].append(a + b + c + d + e)
def pct(v, p): v = sorted(v); return v[min(len(v) - 1, int(p / 100 * len(v)))]
table = {k: {"n": len(v), "p50": round(pct(v, 50), 2), "p95": round(pct(v, 95), 2), "p99": round(pct(v, 99), 2), "max": round(max(v), 2), "mean": round(st.mean(v), 2)} for k, v in S.items() if v}

# Quoted-example search: worst-case behaviour on frequent words (runs on EVERY LLM-path question that contains quotes)
ex = {}
for w in ["ich", "ist", "der", "ich bin", "das ist", "ich habe einen", "Entschuldigung", "Bahnhof", "zzzqqq", "was", "du"]:
    xs = [tm(store.examples, w, 3)[0] for _ in range(3)]
    ex[w] = round(min(xs), 1)
# number of sqlite connections opened per retrieval
import sqlite3; n = {"c": 0}; orig = sqlite3.connect
def counting(*a, **k): n["c"] += 1; return orig(*a, **k)
sqlite3.connect = counting; retriever.search("How do I tell the time?"); sqlite3.connect = orig
# input-length sensitivity
long_q = ("How do I use the dative case and the accusative case and the perfekt tense with separable verbs in a restaurant " * 4)[:490]
sens = {"short (4 words)": pct([tm(retriever.search, "plural of nouns")[0] for _ in range(30)], 50),
        "typical (10 words)": pct([tm(retriever.search, "How do I order food in a restaurant politely?")[0] for _ in range(30)], 50),
        "490 chars": pct([tm(retriever.search, long_q)[0] for _ in range(30)], 50)}
out = {"cold_start": cold, "stages_ms": table, "example_search_ms": ex, "sqlite_connections_per_retrieval": n["c"],
       "retrieval_p50_by_query_length_ms": {k: round(v, 2) for k, v in sens.items()}, "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
(ROOT/"evaluation/results/perf_stages.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
