from backend.app.spelling import speech


def test_markdown_to_speech_text_cleans_formatting():
    raw = "**Dativ Pronomen**: `mir` → *dir*\n| a | b |\n|---|---|\n- *Beispiel*"
    spoken = speech.markdown_to_speech_text(raw)
    assert "**" not in spoken and "`" not in spoken and "|" not in spoken
    assert "becomes" in spoken and "Dativ Pronomen" in spoken


def test_bilingual_segment_splitting_and_wav_concat():
    import io, wave
    segs = speech.split_bilingual_segments("Use dative here. Kannst du mir helfen?")
    assert len(segs) == 2
    assert segs[0][0] == speech.EN_VOICE
    assert segs[1][0] == speech.DEFAULT_VOICE

    def make_wav(rate: int) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(b"\x01\x00" * 200)
        return buf.getvalue()

    merged = speech._concat_wav_chunks([make_wav(22050), make_wav(16000)])
    with wave.open(io.BytesIO(merged), "rb") as wf:
        assert wf.getframerate() == 22050
        assert wf.getnframes() > 400
