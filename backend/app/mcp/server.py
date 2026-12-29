"""Local MCP server for the German Tutor (CEFR A1-B2)."""

from mcp.server.fastmcp import FastMCP

from backend.app.rag import lookup, retriever
from backend.app.tutor.guardrails import check_question

mcp = FastMCP("German Tutor Local Tools (A1-B2)")


def validate_input(value: str, field: str) -> str:
    """Validate tool input using the existing tutor guardrails."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    value = value.strip()
    if not value or len(value) > 300:
        raise ValueError(f"{field} must contain between 1 and 300 characters.")
    refusal = check_question(value)
    if refusal:
        raise ValueError(refusal)
    return value


@mcp.tool()
def lookup_german_word(word: str) -> str:
    """Look up a German word, its English meaning, and available article/plural."""
    word = validate_input(word, "Word")
    result = lookup.direct_answer(f"What does {word} mean?")
    if not result:
        return f"No vocabulary entry found for '{word}'."
    return result["answer"] + f"\nSource: {result.get('source', 'Unknown')}"


@mcp.tool()
def conjugate_verb(verb: str) -> str:
    """Retrieve the present-tense conjugation (and Perfekt) of a German verb."""
    verb = validate_input(verb, "Verb")
    result = lookup.direct_answer(f"Conjugate the verb {verb}")
    if not result:
        return f"No conjugation entry found for '{verb}'."
    return result["answer"] + f"\nSource: {result.get('source', 'Unknown')}"


def _search_materials(question: str) -> str:
    question = validate_input(question, "Question")
    result = retriever.search(question, limit=3, char_budget=2400)
    passages = result.get("passages", [])
    if not passages:
        return "No relevant material found in the German knowledge base (A1-B2)."
    output = []
    for i, passage in enumerate(passages, start=1):
        sim = passage.get("similarity")
        sim_line = f"Cosine similarity: {sim:.4f}\n" if sim is not None else ""
        output.append(
            f"PASSAGE {i}\n"
            f"Title: {passage.get('title', 'Unknown')}\n"
            f"Source: {passage.get('source', 'Unknown')}\n"
            f"Page: {passage.get('page', 'Unknown')}\n"
            f"{sim_line}"
            f"Content:\n{passage.get('text', '')}"
        )
    return "\n\n---\n\n".join(output)


@mcp.tool()
def search_german_materials(question: str) -> str:
    """Search the local German course materials (CEFR A1-B2)."""
    return _search_materials(question)


@mcp.tool()
def search_a1_materials(question: str) -> str:
    """Deprecated alias for search_german_materials (searches full A1-B2 corpus)."""
    return _search_materials(question)


if __name__ == "__main__":
    mcp.run(transport="stdio")
