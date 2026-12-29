"""Selective intent-based routing for local MCP tools (CEFR A1-B2)."""

import re
from typing import Optional

_ARTICLE_PREFIX = r"(?:(?:der|die|das|den|dem|des|ein|eine)\s+)?"


def select_tool(question: str) -> Optional[dict]:
    """Return an MCP tool selection, or None when MCP is unnecessary.

    Available tools:
      - lookup_german_word
      - conjugate_verb
      - search_german_materials
    """
    if not isinstance(question, str):
        return None

    question = question.strip()
    if not question or len(question) > 500:
        return None

    normalized = question.casefold()

    # 1. Explicit verb conjugation requests
    conjugation_patterns = [
        r"\bconjugat(?:e|es|ed|ing|ion)\b",
        r"\bhow\s+(?:do|does|can)\s+(?:i|you|we)\s+conjugate\b",
        r"\bhow\s+is\s+\w+\s+conjugated\b",
        r"\bkonjugier(?:e|en|st|t)\b",
        r"\bkonjugation\b",
    ]
    if any(re.search(pattern, normalized) for pattern in conjugation_patterns):
        verb_patterns = [
            r"\bconjugate\s+(?:the\s+)?(?:german\s+)?verb\s+([a-zäöüß]+)\b",
            r"\bconjugate\s+([a-zäöüß]+)\b",
            r"\bconjugation\s+of\s+(?:the\s+)?(?:verb\s+)?([a-zäöüß]+)\b",
            r"\bhow\s+do\s+(?:you|i|we)\s+conjugate\s+([a-zäöüß]+)\b",
            r"\bhow\s+is\s+([a-zäöüß]+)\s+conjugated\b",
            r"\bkonjugiere\s+(?:das\s+)?verb\s+([a-zäöüß]+)\b",
            r"\bkonjugiere\s+([a-zäöüß]+)\b",
            r"\bkonjugation\s+von\s+([a-zäöüß]+)\b",
        ]
        for pattern in verb_patterns:
            match = re.search(pattern, normalized)
            if match:
                return {"name": "conjugate_verb", "arguments": {"verb": match.group(1)}}
        return None

    # 2. Explicit vocabulary lookup / translation (strips optional leading German article)
    lookup_patterns = [
        rf"\bwhat\s+does\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\s+mean\b",
        rf"\bwhat\s+is\s+the\s+meaning\s+of\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\bmeaning\s+of\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\btranslate\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\blook\s+up\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\bdefine\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\bwas\s+bedeutet\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\bbedeutung\s+von\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
        rf"\bübersetze\s+{_ARTICLE_PREFIX}([a-zäöüß]+)\b",
    ]
    for pattern in lookup_patterns:
        match = re.search(pattern, normalized)
        if match:
            return {"name": "lookup_german_word", "arguments": {"word": match.group(1)}}

    # 3. Explicit requests to search learning materials (A1-B2)
    search_action = (
        r"\b(?:find|search(?:\s+for)?|look\s+for|show\s+me|"
        r"retrieve|get|suche(?:\s+nach)?|finde)\b"
    )
    material_target = (
        r"\b(?:(?:a1|a2|b1|b2)\s+)?(?:course\s+)?(?:learning\s+)?"
        r"(?:materials?|resources?|lessons?|worksheets?|"
        r"exercises?|course\s+content|study\s+materials?)\b"
        r"|\blernmaterial(?:ien)?\b"
        r"|\bunterrichtsmaterial(?:ien)?\b"
        r"|\bübungen\b"
        r"|\blektionen\b"
    )
    if re.search(search_action, normalized) and re.search(material_target, normalized):
        return {"name": "search_german_materials", "arguments": {"question": question}}

    return None
