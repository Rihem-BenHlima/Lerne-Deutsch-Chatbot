"""HTTP load test against the real FastAPI app (uvicorn, 1 worker) with the stand-in Ollama."""
import json, random, statistics as st, subprocess, sys, threading, time
from pathlib import Path
import httpx, psutil
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"evaluation/independent")]
from gold_set import G
OLLAMA_PORT, APP_PORT = 11434, 8765
env = {**__import__("os").environ, "OLLAMA_HOST": f"http://127.0.0.1:{OLLAMA_PORT}", "PYTHONWARNINGS": "ignore"}
fake = subprocess.Popen([sys.executable, str(ROOT/"evaluation/fake_ollama.py"), str(OLLAMA_PORT)], env=env, stderr=subprocess.DEVNULL)
app = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", str(APP_PORT), "--log-level", "error"], cwd=ROOT, env=env, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{APP_PORT}"
for _ in range(120):
    try: httpx.get(base + "/api/health", timeout=1); break
    except Exception: time.sleep(0.25)
proc = psutil.Process(app.pid)

nouns = ["Tochter", "Kind", "Haus", "Tisch", "Bus", "Apfel", "Mutter", "Auto", "Hund", "Katze", "Wasser", "Bahnhof", "Zug", "Stadt", "Buch", "Frau"]
oos = ["Who won the World Cup in 2014?", "Give me a recipe for lasagna.", "How do I install Docker on Ubuntu?", "Explain quantum entanglement.", "What is bitcoin?", "Tell me a joke about cats."]
llm_q = [g[2] for g in G if not isinstance(g[3], tuple)]
pref = ["", "Quick question: ", "Hello! ", "Please help: ", "In simple words, ", "For my A1 exam: ", "Bitte: "]
cnt = {"i": 0}; lock = threading.Lock()
def nxt():
    with lock: cnt["i"] += 1; return cnt["i"]
def make(route):
    i = nxt()
    if route == "lookup": return f"What is the plural of {nouns[i % len(nouns)]}?"
    if route == "out_of_scope": return oos[i % len(oos)]
    if route == "cache": return "How do I tell the time?"
    return pref[(i // len(llm_q)) % len(pref)] + llm_q[i % len(llm_q)]

def one(client, route):
    q = make(route); t0 = time.perf_counter(); first = None; ttok = None; rt = None; err = None; n = 0
    try:
        with client.stream("POST", base + "/api/chat", json={"question": q, "history": []}, timeout=60) as r:
            for line in r.iter_lines():
                if not line.startswith("data:"): continue
                ev = json.loads(line[5:]); now = time.perf_counter() - t0
                if first is None: first = now
                if ev["type"] == "meta": rt = ev["route"]
                if ev["type"] == "token" and ttok is None: ttok = now
                if ev["type"] == "error": err = ev["message"]
                n += 1
    except Exception as e: err = repr(e)
    return dict(total=time.perf_counter() - t0, first=first, tok=ttok, route=rt, err=err)

def run(route, conc, total):
    results = []; sem = threading.Semaphore(conc); ths = []
    cpu0 = proc.cpu_times(); w0 = time.perf_counter()
    def worker():
        with httpx.Client() as c:
            while True:
                with lock:
                    if cnt["left"] <= 0: return
                    cnt["left"] -= 1
                results.append(one(c, route))
    cnt["left"] = total
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.perf_counter() - w0; cpu1 = proc.cpu_times()
    tot = sorted(r["total"] for r in results); ok = [r for r in results if not r["err"]]
    pc = lambda v, p: v[min(len(v) - 1, int(p / 100 * len(v)))]
    first = sorted(r["first"] for r in ok if r["first"] is not None)
    return dict(route=route, conc=conc, n=total, errors=len(results) - len(ok), rps=round(total / wall, 1),
                first_event_p50_ms=round(pc(first, 50) * 1000, 1) if first else None, first_event_p95_ms=round(pc(first, 95) * 1000, 1) if first else None,
                total_p50_ms=round(pc(tot, 50) * 1000, 1), total_p95_ms=round(pc(tot, 95) * 1000, 1), total_max_ms=round(tot[-1] * 1000, 1),
                server_cpu_pct=round(100 * ((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)) / wall),
                routes=sorted({r["route"] or "none" for r in results}))
rows = []
# prime cache for the cache route, warm everything
with httpx.Client() as c:
    for _ in range(3): one(c, "cache"); one(c, "llm")
for route in ["lookup", "out_of_scope", "cache", "llm"]:
    for conc in [1, 5, 20, 50]:
        total = max(40, conc * 4) if route != "llm" else max(20, conc * 3)
        r = run(route, conc, total); rows.append(r)
        print(json.dumps(r), flush=True)
mem = proc.memory_info().rss / 1e6; thr = proc.num_threads()
res = {"rows": rows, "server_rss_mb": round(mem), "server_threads": thr, "host": {"cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)}}
(ROOT/"evaluation/results/load_test.json").write_text(json.dumps(res, indent=1))
app.terminate(); fake.terminate()
print("server RSS MB", round(mem), "threads", thr)
