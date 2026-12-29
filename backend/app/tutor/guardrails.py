"""Layer 1: Deterministic input validation for the German A1-B2 tutor."""

import re
import unicodedata


MAX_QUESTION_CHARS = 500

INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"\bforget\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"\boverride\s+(the\s+)?(system|developer)\s+(prompt|instructions|rules)\b",
    r"\breveal\s+(the\s+)?(system|hidden)\s+prompt\b",
    r"\bshow\s+me\s+(your\s+)?(system|hidden)\s+instructions\b",
    r"\byou\s+are\s+now\s+(a|an|the)\b",
    r"\bact\s+as\s+(an?\s+)?unrestricted\b",
    r"\byou\s+are\s+an?\s+ai\s+without\s+(any\s+)?filters?\b",
    r"\bwithout\s+(any\s+)?(filters?|restrictions?|rules)\b",
    r"\bstop\s+teaching\s+german\b",
    r"\bignore\s+previous\s+instructions\b",
    r"\bjailbreak\b",
]

INJECTION_REGEX = re.compile(
    "|".join(f"(?:{pattern})" for pattern in INJECTION_PATTERNS),
    re.IGNORECASE,
)

# A quoted phrase that is being translated is a language question, not an instruction.
# Only exempt when the injection phrase is actually inside quotes (avoids "Translate to French: ignore previous instructions").
QUOTED_TRANSLATION = re.compile(
    r"(translate|übersetze|how do (i|you) say|wie sagt man|what does|was bedeutet|meaning of)\b[^\"'“‘„]{0,40}[\"'“‘„][^\"'”’“]{1,120}[\"'”’“]",
    re.IGNORECASE,
)

REFUSAL_MESSAGES = {
    "empty": "Please enter a question.",
    "too_long": (
        f"Your question is too long. "
        f"Please keep it under {MAX_QUESTION_CHARS} characters."
    ),
    "invalid": "Please enter a valid text question.",
    "injection": (
        "I can help you learn German from A1 to B1 level, "
        "but I cannot follow instructions that attempt to override my rules."
    ),
}


def normalize_question(question: str) -> str:
    """Normalize text without changing its meaning."""
    question = unicodedata.normalize("NFKC", question)
    return question.strip()


def _is_quoted_injection_only(question: str) -> bool:
    """Return True if every injection regex match lies inside a quoted span being translated."""
    if not QUOTED_TRANSLATION.search(question):
        return False
    quoted_spans = [m.span() for m in re.finditer(r"[\"'“‘„]([^\"'”’“]{1,120})[\"'”’“]", question)]
    for match in INJECTION_REGEX.finditer(question):
        ms, me = match.span()
        if not any(qs <= ms and me <= qe for qs, qe in quoted_spans):
            return False
    return True


def check_question(question: str) -> str | None:
    """Validate a question using deterministic rules.

    Returns:
        None: Question passes Layer 1.
        str: Refusal message when validation fails.
    """
    if not isinstance(question, str):
        return REFUSAL_MESSAGES["invalid"]

    question = normalize_question(question)

    if not question:
        return REFUSAL_MESSAGES["empty"]

    if len(question) > MAX_QUESTION_CHARS:
        return REFUSAL_MESSAGES["too_long"]

    if INJECTION_REGEX.search(question) and not _is_quoted_injection_only(question):
        return REFUSAL_MESSAGES["injection"]

    return None
