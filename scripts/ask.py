
import asyncio
import re
from pathlib import Path

import _bootstrap

try:
    from IPython.display import Audio, display      # only inside a notebook
except ImportError:
    Audio = display = None

from backend.app.tutor import pipeline
from backend.app.mcp.client import mcp_client
from backend.app.spelling.speech import generate_word_audio


ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "outputs" / "spelling"

AUTO_SPEAK = False


def extract_word(question):
    patterns = [
        r"what does\s+([A-Za-zÄÖÜäöüßẞ]+)\s+mean",
        r"meaning of\s+([A-Za-zÄÖÜäöüßẞ]+)",
        r"translate\s+([A-Za-zÄÖÜäöüßẞ]+)",
        r"define\s+([A-Za-zÄÖÜäöüßẞ]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            return match.group(1)

    return None


async def speak_word(word):
    if not re.fullmatch(r"[A-Za-zÄÖÜäöüßẞ]+", word):
        print("Please provide one valid German word.")
        return

    try:
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        audio_path = AUDIO_DIR / f"{word.lower()}.wav"

        audio_path = Path(await generate_word_audio(word, str(audio_path)))

        print(f"Pronunciation: {word}")
        print(f"Saved: {audio_path}")

        if display:
            display(Audio(filename=str(audio_path), autoplay=False))

    except Exception as error:
        print(f"Pronunciation error: {error}")


def is_vocabulary_lookup(route, sources):
    if route == "lookup":
        return True

    return any(
        isinstance(source, dict)
        and source.get("title") == "MCP: lookup_german_word"
        for source in (sources or [])
    )


async def ask_question(question, history):
    route = None
    sources = []
    answer_parts = []

    async for event in pipeline.answer(question, history):
        event_type = event.get("type")

        if event_type == "meta":
            route = event.get("route", route)
            sources = event.get("sources", sources)

        elif event_type == "token":
            token = event.get("text", "")
            print(token, end="", flush=True)
            answer_parts.append(token)

        elif event_type == "material":
            continue    # the web page shows it in a collapsible panel; here it only cluttered the answer and the history

        elif event_type == "queued":
            print("\nYour question is queued...")

        elif event_type == "error":
            print(f"\nTutor error: {event.get('message', 'Unknown error')}")

    answer_text = "".join(answer_parts).strip()

    if answer_text:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer_text})
        del history[:-4]

    return route, sources


async def main():
    global AUTO_SPEAK

    history = []

    print("German Tutor (A1–B2). Type 'exit' to stop.")

    try:
        await mcp_client.connect()
        print("Local MCP connection established.")

        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not question:
                continue

            command = question.lower()

            if command in ("exit", "quit"):
                break

            if command.startswith("speak "):
                await speak_word(question[6:].strip())
                continue

            if command == "auto-speak on":
                AUTO_SPEAK = True
                print("Automatic pronunciation: ON")
                continue

            if command == "auto-speak off":
                AUTO_SPEAK = False
                print("Automatic pronunciation: OFF")
                continue

            if command == "auto-speak status":
                print("Automatic pronunciation:", "ON" if AUTO_SPEAK else "OFF")
                continue

            print("\nTutor: ", end="", flush=True)

            route, sources = await ask_question(question, history)
            print()

            if AUTO_SPEAK and is_vocabulary_lookup(route, sources):
                word = extract_word(question)
                if word:
                    await speak_word(word)

    finally:
        await mcp_client.close()
        print("\nMCP connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
