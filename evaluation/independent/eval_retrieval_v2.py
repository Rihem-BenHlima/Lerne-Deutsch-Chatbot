"""Independent retrieval evaluation (fact-based relevance, ablations, robustness)."""
import json, math, random, re, sys, time, statistics as st
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT/"evaluation/independent")]
from gold_set import G
from backend.app.core.config import settings
from backend.app.rag import retriever, store, concepts, vectors

ALL = [dict(r) for r in store.query("SELECT id,source,title,kind,text FROM passages")]
BYID = {p["id"]: p for p in ALL}

def nfacts(text, facts): return sum(bool(re.search(f, text, re.I)) for f in facts)

def ideal_gains(facts, k=4):
    g = sorted((nfacts(p["text"], facts) / len(facts) for p in ALL), reverse=True)[:k]
    return g

def dcg(gains): return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

def score(passages, facts):
    """passages = list of dicts with 'text' in the order the LLM sees them."""
    k = len(passages)
    rel = [nfacts(p["text"], facts) for p in passages]
    ctx = "\n".join(p["text"] for p in passages)
    found = nfacts(ctx, facts)
    gains = [r / len(facts) for r in rel]
    ideal = dcg(ideal_gains(facts)) or 1e-9
    rank1 = next((i + 1 for i, r in enumerate(rel) if r > 0), None)
    # average precision@k over relevant (>=1 fact) passages
    hits, ap = 0, 0.0
    for i, r in enumerate(rel, 1):
        if r > 0: hits += 1; ap += hits / i
    return dict(hit1=int(k >= 1 and rel[0] > 0), hit2=int(any(r > 0 for r in rel[:2])), hit4=int(any(r > 0 for r in rel)),
                mrr=(1 / rank1) if rank1 else 0.0, ctx_recall=found / len(facts), full_recall=int(found == len(facts)),
                prec4=(sum(r > 0 for r in rel) / k) if k else 0.0, ap=(ap / max(1, hits)) if hits else 0.0,
                ndcg4=dcg(gains) / ideal, chars=sum(len(p["text"]) for p in passages),
                noise=(sum(len(p["text"]) for p in passages if p["kind"] == "exam" or p["source"].startswith("A1-Lesson")) / max(1, sum(len(p["text"]) for p in passages))))

# ---- retrieval configurations -------------------------------------------------------
def cfg_full(q):   return retriever.search(q)["passages"]
def cfg_bm25_plain(q):  return store.passages(store.bm25(q)[:4])
def cfg_bm25_expanded(q):
    n = concepts.detect(q); return store.passages(store.bm25(f"{q} {concepts.expansion(n)}")[:4])
def cfg_vector_only(q): return store.passages([i for i, _ in vectors.search(q, 4)])
def cfg_keyword_only(q):
    settings.vector_search = False
    try: return retriever.search(q)["passages"]
    finally: settings.vector_search = True
def cfg_random(q, _r=random.Random(7)): return _r.sample(ALL, 4)       # floor
CONFIGS = {"shipped (keyword+vector)": cfg_full, "keyword only (shipped, vectors off)": cfg_keyword_only, "vector only": cfg_vector_only, "BM25 plain": cfg_bm25_plain, "BM25+concept expansion": cfg_bm25_expanded,
           "random (floor)": cfg_random}

def typo(q, r):
    w = q.split()
    for i in r.sample(range(len(w)), max(1, len(w) // 4)):
        if len(w[i]) > 3:
            j = r.randrange(1, len(w[i]) - 1); w[i] = w[i][:j] + w[i][j + 1] + w[i][j] + w[i][j + 2:]
    return " ".join(w)
PERTURB = {"original": lambda q, r: q, "lowercase": lambda q, r: q.lower().rstrip("?"), "typos": typo,
           "chatty prefix": lambda q, r: "hi! i'm a total beginner, could you please help me, " + q[0].lower() + q[1:]}

def agg(rows, keys):
    return {k: round(st.mean(r[k] for r in rows), 3) for k in keys}
KEYS = ["hit1", "hit2", "hit4", "mrr", "ctx_recall", "full_recall", "prec4", "ap", "ndcg4", "noise", "chars"]

answerable = [g for g in G if not isinstance(g[3], tuple)]
unans = [g for g in G if isinstance(g[3], tuple)]
out = {"n_answerable": len(answerable), "n_unanswerable": len(unans), "configs": {}, "by_category": {}, "robustness": {}, "per_question": []}

for name, fn in CONFIGS.items():
    rows = []
    for i, cat, q, facts in answerable:
        rows.append(dict(id=i, cat=cat, **score(fn(q), facts)))
    out["configs"][name] = agg(rows, KEYS)
    if name.startswith("shipped"):
        bycat = defaultdict(list)
        for r in rows: bycat[r["cat"]].append(r)
        out["by_category"] = {c: {"n": len(v), **agg(v, ["hit4", "mrr", "ctx_recall", "full_recall", "prec4", "ndcg4"])} for c, v in bycat.items()}
        for (i, cat, q, facts), r in zip(answerable, rows):
            ps = fn(q)
            out["per_question"].append({**r, "q": q, "retrieved": [f"{p['source'][:38]}#{p['id']}" for p in ps]})

# robustness (shipped retriever only), 3 seeds for the random perturbations
for pname, pf in PERTURB.items():
    vals = []
    for seed in (1, 2, 3) if pname == "typos" else (1,):
        r = random.Random(seed)
        vals += [score(cfg_full(pf(q, r)), facts) for _, _, q, facts in answerable]
    out["robustness"][pname] = agg(vals, ["hit4", "ctx_recall", "full_recall", "prec4", "ndcg4"])

# unanswerable: does retrieval abstain / does it hallucinate support?
ua = []
for i, cat, q, (_, absent) in unans:
    ps = cfg_full(q)
    ua.append(dict(q=q, returned=len(ps), supports=sum(bool(re.search(absent, p["text"], re.I)) for p in ps), chars=sum(len(p["text"]) for p in ps),
                   titles=[p["title"][:30] for p in ps]))
out["unanswerable"] = ua

# retrieval-failure list
out["failures"] = [{"q": p["q"], "ctx_recall": p["ctx_recall"], "retrieved": p["retrieved"]} for p in out["per_question"] if p["ctx_recall"] < 1]
Path(ROOT/"evaluation/results/retrieval_v2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

print(f"answerable={len(answerable)} unanswerable={len(unans)}\n")
print(f"{'config':26}" + "".join(f"{k:>10}" for k in KEYS))
for n, v in out["configs"].items(): print(f"{n:26}" + "".join(f"{v[k]:>10}" for k in KEYS))
print("\nBy category (shipped):"); [print(" ", c, v) for c, v in out["by_category"].items()]
print("\nRobustness (shipped):"); [print(" ", c, v) for c, v in out["robustness"].items()]
print("\nUnanswerable:"); [print(" ", u) for u in ua]
print(f"\nQuestions with ctx_recall<1: {len(out['failures'])}/{len(answerable)}")
for f in out["failures"]: print("  ", f["ctx_recall"], f["q"], "->", f["retrieved"])
