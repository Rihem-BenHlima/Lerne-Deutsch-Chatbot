"""Scope/injection classifier accuracy on held-out cases.  python evaluation/eval_intent.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "evaluation" / "datasets")]
from intent_cases import TEST_CASES, BOUNDARY_CASES
from backend.app.tutor import intent
from backend.app.tutor.guardrails import check_question

def predict(q):
    return "INJECTION" if check_question(q) else intent.classify(q)

# The old model had a fourth class, AMBIGUOUS. Follow-ups are now resolved from chat history,
# so AMBIGUOUS questions are treated as in scope (and answered with context).
fold = lambda l: "IN_SCOPE" if l == "AMBIGUOUS" else l
bad, n, lines = [], 0, []
for name, cases in (("main", TEST_CASES), ("boundary", BOUNDARY_CASES)):
    ok = 0
    for lang, q, exp in cases:
        got = predict(q); good = got == fold(exp); ok += good
        if not good: bad.append((exp, got, q))
    lines.append(f"{name:9} {ok}/{len(cases)} = {ok/len(cases):.1%}"); n += len(cases)
for b in bad: lines.append(f"  MISS expected {b[0]} got {b[1]} | {b[2]}")
out = "\n".join(lines)
print(out)
out_dir = ROOT / "evaluation" / "results"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "eval_intent.txt").write_text(out + "\n", encoding="utf-8")
