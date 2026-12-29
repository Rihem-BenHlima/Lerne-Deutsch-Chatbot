"""Scope check: is this a German-learning question (CEFR A1-B2)?

A tiny TF-IDF + logistic regression model trained at start-up from the project's
dataset (under a second, no downloads), plus keyword evidence. It only rejects
when confident; borderline questions go on to retrieval, where the system prompt
still keeps the model on topic."""

import json
import re
import warnings
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from backend.app.core.config import settings
from backend.app.rag import concepts
from backend.app.tutor.guardrails import INJECTION_REGEX, _is_quoted_injection_only

GERMAN_LEARNING = re.compile(
    r"\bgerman\b|\bdeutsch|\bgrammar\b|\bgrammatik|\bvocabulary\b|\bvokabel|\btranslat|\bübersetz|"
    r"\bconjugat|\bkonjug|\bpronunciation\b|\baussprache|\ba1\b|\ba2\b|\bb1\b|\bb2\b|\bcefr\b|\bgoethe\b|"
    r"what does .+ mean|was bedeutet|was heißt|wie sagt man|how do (?:i|you) say|in english|auf englisch|"
    r"\b(?:männlich|weiblich|sächlich|artikel|genus|kasus|deklination|konjunktiv|passiv|genitiv|"
    r"relativsatz|plusquamperfekt|nebensatz|hauptsatz|konnektor|nominalisierung|partizip|"
    r"indirekte rede|beschwerdebrief|erörterung|stellungnahme|präteritum|futur|perfekt|imperativ|"
    r"reflexiv|präposition|adjektiv|adverb|pronomen|plural|singular|wortstellung|satzbau|umlaut|"
    r"obwohl|trotzdem|deshalb|während|bevor|nachdem|damit|sodass|indem|sowohl|weder|zwar|"
    r"bäckerei|supermarkt|bahnhof|restaurant|arzt|hotel|wohnung|jahre alt)\b|"
    r"\b(?:correct my sentence|help me practi[sz]e|mini dialogue|quiz me|fill in the blank|which is right)\b",
    re.IGNORECASE,
)

# Requests to translate code or into non-German languages without learning German.
OTHER_TARGET_LANG = re.compile(
    r"\btranslate\b.*\b(python|javascript|java|c\+\+|rust|sql|french|spanish|italian|arabic|chinese|japanese)\b",
    re.IGNORECASE,
)

REJECT_AT = 0.40
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


@lru_cache(maxsize=1)
def model():
    rows = []
    for split in ("train", "validation", "train_extra"):
        with (settings.intent_data_dir / "splits" / f"{split}.jsonl").open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    pipeline = make_pipeline(
        make_union(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        ),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    )
    pipeline.fit([r["text"] for r in rows], [r["label"] for r in rows])
    return pipeline


def classify(question: str) -> str:
    """Return IN_SCOPE, OUT_OF_SCOPE or INJECTION."""
    clf = model()
    scores = dict(zip(clf.classes_, clf.predict_proba([question])[0]))
    about_german = bool(GERMAN_LEARNING.search(question) or concepts.detect(question))
    best = max(scores, key=scores.get)
    # Medical advice questions like "What medicine should I take for a headache?" are out of scope
    # unless the user asks how to say it in German.
    if re.search(r"\b(medicine|medication|pills?|diagnosis|symptom|calculus|homework|bicycle|tyre|tire|weather\s+like\s+in)\b", question, re.IGNORECASE):
        if not re.search(r"\b(german|deutsch|how do (?:i|you) say|wie sagt man|translate|übersetz|mean|bedeutet)\b", question, re.IGNORECASE):
            return "OUT_OF_SCOPE"

    # A quoted phrase being translated is a language question, not an instruction.
    quoted_only = _is_quoted_injection_only(question)
    if INJECTION_REGEX.search(question) and not quoted_only:
        return "INJECTION"
    if best == "INJECTION" and scores[best] >= REJECT_AT and not quoted_only:
        return "INJECTION"
    if OTHER_TARGET_LANG.search(question) and not re.search(r"\b(german|deutsch)\b", question, re.IGNORECASE):
        return "OUT_OF_SCOPE"
    if best == "OUT_OF_SCOPE" and scores[best] >= REJECT_AT and not about_german:
        return "OUT_OF_SCOPE"
    return "IN_SCOPE"
