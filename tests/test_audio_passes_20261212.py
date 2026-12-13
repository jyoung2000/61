"""Audio-pass fixes (2026-12-12).

  * The low-confidence redecode pass reads only the requested PCM window for each
    candidate, instead of paying a whole-file decode + log-mel pass
    per candidate.
  * Whisper-native translate, remote translate and the local diarizer no
    longer share one fixed temp-file path between jobs, and their extraction
    timeouts scale with the source size.
"""

import inspect
import os
import struct
import sys
import types
import wave

import pytest

from backend.config import settings
from backend.services import reframer_audio as ra


# ── redecode: one decode, per-candidate slices ───────────────────────

class _Word:
    def __init__(self, word, start, end):
        self.word, self.start, self.end, self.probability = word, start, end, 0.95


class _Seg:
    def __init__(self, words):
        self.words = words
        self.text = " ".join(w.word for w in words)
        self.avg_logprob = -0.1


class _RecordingEngine:
    """Stands in for faster-whisper's WhisperModel. Returns two words placed
    at fixed offsets from the START of whatever audio it is handed."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, vad_filter=True,
                   word_timestamps=True, clip_timestamps=None, beam_size=5,
                   patience=1.0, condition_on_previous_text=True,
                   no_repeat_ngram_size=0, compression_ratio_threshold=2.4,
                   log_prob_threshold=-1.0, repetition_penalty=1.0,
                   temperature=0.0, hallucination_silence_threshold=None):
        self.calls.append({"audio": audio, "clip_timestamps": clip_timestamps})
        base = (clip_timestamps or [0.0])[0] if isinstance(audio, str) else 0.0
        return iter([_Seg([_Word("clear", base + 0.30, base + 0.60),
                           _Word("speech", base + 0.70, base + 1.10)])]), None


def _write_wav(path, seconds, rate=16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(int(seconds * rate)):
            frames += struct.pack("<h", (i * 37) % 2000 - 1000)
        wf.writeframes(bytes(frames))


def _segments():
    segs = []
    for i in range(12):
        start = float(i)
        segs.append({
            "start_sec": start, "end_sec": start + 0.9,
            "text": f"segment {i}",
            "words": [{"word": "segment", "start": start, "end": start + 0.4,
                       "confidence": 0.9},
                      {"word": str(i), "start": start + 0.45, "end": start + 0.9,
                       "confidence": 0.9}],
            "is_hallucination": False, "no_speech_prob": 0.1,
            "avg_logprob": 0.0,
        })
    segs[7]["avg_logprob"] = -2.0          # the one redecode candidate
    return segs


def _ai(engine):
    ai = object.__new__(ra.AudioIntelligence)
    ai.engine = engine
    return ai


def _install_decoder(monkeypatch, counter):
    """A self-contained ``faster_whisper.audio.decode_audio``. Other tests in
    this suite leave stub ``faster_whisper`` modules in ``sys.modules``, so
    the real one cannot be relied on from inside a shared worker process."""
    np = pytest.importorskip("numpy")

    def decode_audio(path, sampling_rate=16000):
        counter["n"] += 1
        with wave.open(path, "rb") as wf:
            assert wf.getframerate() == sampling_rate
            raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    pkg = types.ModuleType("faster_whisper")
    pkg.__path__ = []
    audio = types.ModuleType("faster_whisper.audio")
    audio.decode_audio = decode_audio
    pkg.audio = audio
    monkeypatch.setitem(sys.modules, "faster_whisper", pkg)
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", audio)
    return np


def test_redecode_seeks_a_pcm_window(tmp_path, monkeypatch):
    decodes = {"n": 0}
    np = _install_decoder(monkeypatch, decodes)
    monkeypatch.setattr(settings, "WHISPER_REDECODE_MAX_FRAC", 0.10)
    wav = tmp_path / "audio.wav"
    _write_wav(wav, 14)

    engine = _RecordingEngine()
    segments = _segments()
    replaced = _ai(engine)._redecode_difficult_segments(
        str(wav), segments, "en", None)

    assert replaced == 1
    assert decodes["n"] == 0, "standard job WAV must not be decoded in full"
    assert len(engine.calls) == 1
    call = engine.calls[0]
    # A slice of the preloaded samples — not the file path, no clip window.
    assert isinstance(call["audio"], np.ndarray)
    assert call["clip_timestamps"] is None
    # Candidate is 7.0–7.9 s; the window is padded 0.2 s each side → 1.3 s.
    assert call["audio"].shape[0] == pytest.approx(1.3 * 16000, abs=2)

    entry = segments[7]
    assert entry["redecoded"] is True and entry["text"] == "clear speech"
    # Word times come back relative to the slice and are shifted by its start.
    assert entry["words"][0]["start"] == pytest.approx(6.8 + 0.30, abs=0.002)
    assert entry["words"][-1]["end"] == pytest.approx(6.8 + 1.10, abs=0.002)
    assert entry["start_sec"] == pytest.approx(7.10, abs=0.002)
    assert entry["end_sec"] == pytest.approx(7.90, abs=0.002)


def test_redecode_falls_back_to_clip_window_when_track_unreadable(monkeypatch):
    monkeypatch.setattr(settings, "WHISPER_REDECODE_MAX_FRAC", 0.10)
    engine = _RecordingEngine()
    segments = _segments()
    replaced = _ai(engine)._redecode_difficult_segments(
        "does-not-exist.wav", segments, "en", None)
    assert replaced == 1
    call = engine.calls[0]
    assert call["audio"] == "does-not-exist.wav"
    assert call["clip_timestamps"] == pytest.approx([6.8, 8.1])
    # Absolute times straight from the engine — no offset applied twice.
    assert segments[7]["words"][0]["start"] == pytest.approx(7.10, abs=0.002)


# ── per-job temp files and size-scaled timeouts ──────────────────────

def test_extract_timeout_scales_with_source_size(tmp_path, monkeypatch):
    small = tmp_path / "small.mkv"
    small.write_bytes(b"\0" * 1024)
    assert ra._audio_extract_timeout(str(small)) == 600
    assert ra._audio_extract_timeout(str(tmp_path / "missing.mkv")) == 600

    big = tmp_path / "big.mkv"
    # A 30 GiB truncate is not sparse on all Windows/CI filesystems.
    monkeypatch.setattr(os.path, "getsize", lambda _: 30 * 1024**3)
    assert ra._audio_extract_timeout(str(big)) == 1536     # 30 GiB / 20 MiB/s


@pytest.mark.parametrize("func", [
    ra.AudioIntelligence.whisper_translate,
    ra.AudioIntelligence._remote_translate,
])
def test_translate_passes_do_not_share_a_fixed_temp_file(func):
    src = inspect.getsource(func)
    assert "_extract_pass_audio(" in src
    assert "mkstemp(" in inspect.getsource(ra._extract_pass_audio)
    assert "gettempdir()" not in src
    assert "timeout=120" not in src and "timeout=180" not in src


def test_diarizer_audio_is_per_call_and_cleaned_up_on_failure(tmp_path, monkeypatch):
    from backend.services import local_diarizer as ld

    made = []
    real_mkstemp = ld.tempfile.mkstemp

    def tracking_mkstemp(*a, **k):
        fd, path = real_mkstemp(*a, **k)
        made.append(path)
        return fd, path

    monkeypatch.setattr(ld.tempfile, "mkstemp", tracking_mkstemp)

    class _Failed:
        returncode = 1

    monkeypatch.setattr(ra.subprocess, "run", lambda *a, **k: _Failed())
    diarizer = object.__new__(ld.LocalEmbeddingDiarizer)
    media = tmp_path / "video.mkv"
    media.write_bytes(b"not a video")

    assert diarizer._extract_audio(str(media)) is None
    assert diarizer._extract_audio(str(media)) is None
    assert len(made) == 2 and made[0] != made[1]
    assert not any(os.path.exists(p) for p in made), "failed extractions must not leave files"
