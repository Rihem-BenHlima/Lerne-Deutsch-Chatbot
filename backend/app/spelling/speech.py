"""Offline German text-to-speech using Piper (de_DE-thorsten-medium)."""

import asyncio
import io
import re
import wave
from collections import OrderedDict
from pathlib import Path
from threading import Lock

DEFAULT_VOICE = "de_DE-thorsten-medium"
EN_VOICE = "en_US-lessac-medium"
MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "piper"
MAX_TEXT_CHARS = 180
_CACHE_SIZE = 64

_voices: dict = {}
_audio_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_cache_lock = Lock()


def validate_word(word: str) -> str:
    word = word.strip()
    if not word:
        raise ValueError("Word cannot be empty.")
    if not re.fullmatch(r"[A-Za-zÄÖÜäöüßẞ]+", word):
        raise ValueError("Please enter a valid German word.")
    return word


def validate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Allow a single German word or a short phrase/sentence for pronunciation."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        raise ValueError("Please enter a German word or phrase.")
    if len(text) > max_chars:
        raise ValueError(f"Please keep the text under {max_chars} characters.")
    if not re.fullmatch(r"[A-Za-zÄÖÜäöüßẞ0-9\s.,!?;:\-–—'\"„“”‘’()]+", text):
        raise ValueError("Please enter valid German text without special symbols.")
    return text


def voice_model_path(voice: str = DEFAULT_VOICE) -> Path:
    return MODEL_DIR / f"{voice}.onnx"


def voice_available(voice: str = DEFAULT_VOICE) -> bool:
    """Return True only when piper-tts is importable and the local .onnx voice exists."""
    if not voice_model_path(voice).exists():
        return False
    try:
        import piper  # noqa: F401
        return True
    except ImportError:
        return False


def setup_hint(voice: str = DEFAULT_VOICE) -> str:
    return (
        f"Offline voice '{voice}' is not installed yet. Run once on your machine:\n"
        f"pip install piper-tts\n"
        f"python -m piper.download_voices {voice} --download-dir models/piper"
    )


def _load_voice(voice: str):
    if voice not in _voices:
        try:
            from piper import PiperVoice
        except ImportError as error:
            raise RuntimeError(setup_hint(voice)) from error
        model = voice_model_path(voice)
        if not model.exists():
            raise RuntimeError(setup_hint(voice))
        _voices[voice] = PiperVoice.load(str(model))
    return _voices[voice]


def _synthesize(word: str, path: Path, voice: str) -> None:
    piper_voice = _load_voice(voice)
    with wave.open(str(path), "wb") as wav_file:
        piper_voice.synthesize_wav(word, wav_file)


def _synthesize_bytes_sync(text: str, voice: str) -> bytes:
    key = (voice, text.casefold())
    with _cache_lock:
        if key in _audio_cache:
            _audio_cache.move_to_end(key)
            return _audio_cache[key]

    piper_voice = _load_voice(voice)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        piper_voice.synthesize_wav(text, wav_file)
    data = buf.getvalue()
    if not data:
        raise RuntimeError("Audio could not be generated.")

    with _cache_lock:
        _audio_cache[key] = data
        _audio_cache.move_to_end(key)
        while len(_audio_cache) > _CACHE_SIZE:
            _audio_cache.popitem(last=False)
    return data


async def generate_word_audio(word: str, output_path: str, voice: str = DEFAULT_VOICE) -> str:
    """Generate German pronunciation offline with Piper and save it as a WAV file."""
    word = validate_word(word)
    path = Path(output_path).with_suffix(".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(_synthesize, word, path, voice)
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError("Audio file was not generated.")
    return str(path)


async def synthesize_wav_bytes(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Generate offline German pronunciation WAV bytes (in-memory, LRU cached)."""
    cleaned = validate_text(text)
    return await asyncio.to_thread(_synthesize_bytes_sync, cleaned, voice)


def markdown_to_speech_text(markdown: str, max_chars: int = 700) -> str:
    """Convert a markdown tutor reply into clean spoken text (capped at max_chars)."""
    text = markdown or ""
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^\|[-:\s|]+\|$", " ", text, flags=re.MULTILINE)
    text = text.replace("|", ", ").replace("→", " becomes ")
    text = re.sub(r"[*_~#>•]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[: end + 1].strip() if end > 120 else cut.rsplit(" ", 1)[0].strip()


_DE_HINTS = frozenset({
    "ich", "du", "er", "sie", "es", "wir", "ihr", "der", "die", "das", "den", "dem", "des",
    "ein", "eine", "einen", "einem", "einer", "ist", "sind", "bin", "bist", "seid", "haben",
    "hat", "habe", "hast", "mir", "dir", "ihm", "uns", "euch", "ihnen", "nicht", "und",
    "oder", "aber", "weil", "obwohl", "trotzdem", "mit", "auf", "nach", "bei", "von", "aus",
    "seit", "wie", "was", "wer", "wo", "wann", "warum", "bitte", "danke", "guten", "morgen",
    "tag", "abend", "hallo", "deutsch", "uhr", "halb", "viertel", "kann", "könnte", "hätte",
    "wäre", "würde", "gestern", "heute", "morgen", "beispiel", "gehe", "trinke", "kaffee",
})
_EN_HINTS = frozenset({
    "the", "is", "are", "you", "what", "how", "why", "when", "where", "with", "for", "from",
    "this", "that", "these", "those", "have", "has", "can", "could", "would", "should",
    "example", "examples", "means", "mean", "german", "english", "verb", "noun", "case",
    "dative", "accusative", "nominative", "pronoun", "pronouns", "sentence", "because",
    "although", "instead", "answer", "time", "please", "thank", "in", "to", "of", "and",
})


def _is_german_segment(text: str) -> bool:
    if re.search(r"[äöüßÄÖÜẞ]", text):
        return True
    words = re.findall(r"[A-Za-z]+", text.lower())
    if not words:
        return True
    de_score = sum(1 for w in words if w in _DE_HINTS)
    en_score = sum(1 for w in words if w in _EN_HINTS)
    return de_score > en_score


def split_bilingual_segments(text: str) -> list[tuple[str, str]]:
    """Split text into [(voice_name, chunk)] for English/German dual-voice TTS."""
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|(?<=:)\s+", text) if p.strip()]
    if not raw_parts:
        return []
    merged: list[tuple[str, str]] = []
    for part in raw_parts:
        voice = DEFAULT_VOICE if _is_german_segment(part) else EN_VOICE
        if merged and merged[-1][0] == voice:
            merged[-1] = (voice, f"{merged[-1][1]} {part}")
        else:
            merged.append((voice, part))
    return merged


def _concat_wav_chunks(wav_chunks: list[bytes]) -> bytes:
    """Concatenate mono/stereo PCM WAV chunks into one WAV byte stream."""
    if len(wav_chunks) == 1:
        return wav_chunks[0]
    import numpy as np

    all_frames: list[bytes] = []
    base_params = None
    for chunk in wav_chunks:
        with wave.open(io.BytesIO(chunk), "rb") as wf:
            params = wf.getparams()
            frames = wf.readframes(params.nframes)
            if base_params is None:
                base_params = params
                all_frames.append(frames)
                continue
            # Resample linearly if sample rates differ between English and German voices.
            if params.framerate != base_params.framerate and params.sampwidth == 2 and params.nchannels == 1:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                new_len = max(1, int(round(len(arr) * (base_params.framerate / params.framerate))))
                resampled = np.interp(
                    np.linspace(0, max(0, len(arr) - 1), new_len),
                    np.arange(len(arr)),
                    arr,
                ).astype(np.int16)
                frames = resampled.tobytes()
            all_frames.append(frames)

    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(base_params.nchannels)
        wf.setsampwidth(base_params.sampwidth)
        wf.setframerate(base_params.framerate)
        pause = b"\x00" * (int(base_params.framerate * 0.12) * base_params.sampwidth * base_params.nchannels)
        wf.writeframes(pause.join(all_frames))
    return out.getvalue()


def _synthesize_uncached_sync(text: str, voice: str) -> bytes:
    piper_voice = _load_voice(voice)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        piper_voice.synthesize_wav(text, wav_file)
    data = buf.getvalue()
    if not data:
        raise RuntimeError("Audio could not be generated.")
    return data


def _synthesize_bilingual_sync(text: str, default_voice: str) -> bytes:
    if not voice_available(EN_VOICE):
        return _synthesize_uncached_sync(text, default_voice)
    segments = split_bilingual_segments(text)
    if not segments:
        return _synthesize_uncached_sync(text, default_voice)
    chunks = [_synthesize_uncached_sync(chunk, v) for v, chunk in segments]
    return _concat_wav_chunks(chunks)


async def synthesize_reply_wav_bytes(markdown: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Synthesize an ephemeral assistant reply to WAV bytes (dual EN/DE when en voice is installed)."""
    spoken = markdown_to_speech_text(markdown)
    if not spoken:
        raise ValueError("Nothing to speak.")
    return await asyncio.to_thread(_synthesize_bilingual_sync, spoken, voice)
