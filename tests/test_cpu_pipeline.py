"""Regression checks for CPU-only inference, timing and export."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import wave

import pytest

from backend.config import settings
from backend.services import clip_exporter, reframer_audio as audio, reframer_clipper
from backend.services.nmt_translator import _thread_options
from backend.services.pipeline_helpers import build_precondition_filters
from backend.services.reframer_perceiver import Perceiver
from backend.services.speech_coverage import local_vad_parameters
from backend.services.transcript_dedup import recurring_dialogue_starts


@pytest.mark.parametrize("cores", [1, 2, 4, 8, 16])
def test_opus_budget(cores):
    opts = _thread_options(SimpleNamespace(), cores)
    assert opts["inter_threads"] == min(4, cores)
    assert 1 <= opts["intra_threads"] * opts["inter_threads"] <= cores


def test_explicit_budget():
    opts = SimpleNamespace(NMT_CT2_INTER_THREADS=2, NMT_CT2_INTRA_THREADS=3)
    assert _thread_options(opts, 4) == {"inter_threads": 2, "intra_threads": 3}


def test_local_vad_contract_does_not_mutate_remote_parameters():
    from faster_whisper.vad import VadOptions
    original = {"threshold": 0.25, "speech_pad_ms": 100}
    opts = VadOptions(**local_vad_parameters(original))
    assert opts.onset == 0.25 and 0 < opts.offset < opts.onset
    assert original == {"threshold": 0.25, "speech_pad_ms": 100}


def test_timestamp_opt_in_and_window_units(monkeypatch):
    monkeypatch.setattr(settings, "WHISPER_BATCHED_TIMESTAMPS", False)
    assert "without_timestamps" not in audio._batched_decoding_kwargs(lambda: None)
    monkeypatch.setattr(settings, "WHISPER_BATCHED_TIMESTAMPS", True)
    assert audio._batched_decoding_kwargs(lambda: None)["without_timestamps"] is False
    assert audio._batched_windows([(-2, 31), (32, 32), (34, 34.5)]) == [
        {"start": 0, "end": 480000}, {"start": 480000, "end": 496000},
        {"start": 544000, "end": 552000}]


def test_normalization_is_explicit():
    assert "loudnorm=" in build_precondition_filters(True, 30)
    assert "dynaudnorm=" in build_precondition_filters(True, 30, normalizer="dynaudnorm")
    assert "norm=" not in build_precondition_filters(True, 30, normalizer="none")
    assert build_precondition_filters(False, 30) is None


@pytest.fixture
def pcm(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PIPELINE_REUSE_JOB_AUDIO", True)
    video = tmp_path / "source.mp4"
    video.touch()
    wav = tmp_path / "audio.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes((0, 64)) * 16000)
    return str(video), wav


def test_borrowed_audio_kept_and_stale_rejected(pcm, monkeypatch):
    video, wav = pcm
    assert audio._shared_job_audio(video) == str(wav)
    monkeypatch.setattr(audio, "_extract_pass_audio", lambda *a: pytest.fail("duplicate extract"))
    result = SimpleNamespace(audio_rms={}, duration_ms=1000)
    Perceiver._extract_audio_rms(SimpleNamespace(path=video), result)
    assert result.audio_rms == {i * 100: 0.5 for i in range(10)}
    assert wav.is_file()
    os.utime(wav, (10, 10))
    assert audio._shared_job_audio(video) is None
    wav.write_bytes(b"bad" * 1000)
    assert audio._shared_job_audio(video) is None


def test_translate_borrows_pcm_and_uses_absolute_sample_ranges(pcm, monkeypatch):
    import faster_whisper
    video, wav = pcm
    calls = []

    class Batch:
        def __init__(self, model):
            pass

        def transcribe(self, path, **kwargs):
            calls.append((path, kwargs))
            return iter([SimpleNamespace(start=0.2, end=0.8, text="Yes.")]), SimpleNamespace(duration=1)

    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", Batch)
    ai = object.__new__(audio.AudioIntelligence)
    ai.engine, ai.device_used, ai.model_name, ai._batch_size = object(), "cpu_int8", "small", 8
    result = ai.whisper_translate(video, "ja", windows=[(0.2, 0.8)])
    assert result[0]["text"] == "Yes."
    assert len(calls) == 1 and calls[0][0] == str(wav) and wav.is_file()
    assert calls[0][1]["task"] == "translate"
    assert calls[0][1]["clip_timestamps"] == [{"start": 3200, "end": 12800}]


def test_only_distinct_well_spaced_dialogue_gets_protected():
    def rows(delta, replies):
        return [dict(start=i * delta + j, text=t)
                for i, reply in enumerate(replies) for j, t in enumerate(("refrain", reply))]
    assert not recurring_dialogue_starts(rows(20, ["echo"] * 5))
    assert not recurring_dialogue_starts(rows(2, list("abcde")))
    cues = rows(20, list("abcde"))
    assert recurring_dialogue_starts(cues) == {0, 20, 40, 60, 80}
    cues[0]["no_speech_prob"] = 0.88
    assert not recurring_dialogue_starts(cues)


def test_preview_single_cpu_attempt_and_atomic_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CLIP_EXPORT_STREAM_COPY", False)
    monkeypatch.setattr(settings, "FFMPEG_THREADS", 2)
    monkeypatch.setattr(clip_exporter, "_gpu_encode_args", lambda *a: ["-c:v", "libx264"])
    target = tmp_path / "out.mp4"
    calls = []

    def encode(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"video")
        assert not target.exists()
        return SimpleNamespace(returncode=int(len(calls) == 1), stderr=b"failed")

    monkeypatch.setattr(reframer_clipper.subprocess, "run", encode)
    assert not reframer_clipper._export_clip("in", str(target), 0, 1)
    assert len(calls) == 1 and not list(tmp_path.iterdir())
    assert calls[0][calls[0].index("-threads:v") + 1] == "2"
    assert reframer_clipper._export_clip("in", str(target), 0, 1)
    assert target.read_bytes() == b"video"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg required")
def test_off_keyframe_trim_and_failed_replacement(tmp_path, monkeypatch):
    src = str(tmp_path / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=24", "-f", "lavfi", "-i", "sine",
                    "-t", "4", "-c:v", "libx264", "-g", "96", "-preset", "ultrafast",
                    "-c:a", "aac", src], check=True)
    monkeypatch.setattr(clip_exporter, "_EXPORT_ROOT", str(tmp_path))
    monkeypatch.setattr(settings, "CLIP_EXPORT_SEO_SIDECAR", False)
    monkeypatch.setitem(clip_exporter.QUALITY_MAX_HEIGHT, "720p", 180)

    def run():
        return Path(asyncio.run(clip_exporter.export_clip(
            "unit", src, 1.25, 3.25, 1, video_width=320, video_height=180,
            export_quality="720p")))

    path = run()
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))["streams"]
    assert {s["codec_type"] for s in streams} == {"video", "audio"}
    for stream in streams:
        assert abs(float(stream["start_time"])) < 0.05
        assert abs(float(stream["duration"]) - 2) < 0.10

    async def fail(**kwargs):
        raise RuntimeError("QA rejection")

    path.write_bytes(b"previous")
    monkeypatch.setattr(clip_exporter, "_validate_export", fail)
    with pytest.raises(RuntimeError, match="QA rejection"):
        run()
    assert path.read_bytes() == b"previous" and list(path.parent.iterdir()) == [path]


def test_opus_uses_target_vocabulary_and_handles_legacy_cache():
    from backend.services.nmt_translator import OpusMTTranslator
    model = OpusMTTranslator("en", "es")
    model._tokenizer = SimpleNamespace(decode=lambda tokens: "▁Buenos▁días.")
    assert model._decode_target([]) == "Buenos días."
    model._target_tokenizer = SimpleNamespace(decode=lambda tokens: "¡Hola!")
    assert model._decode_target([]) == "¡Hola!"


def test_cpu_expiry_never_drops_a_newer_model(monkeypatch):
    import psutil
    from backend.services import reframer_audio as ra

    timers = []

    class Timer:
        def __init__(self, delay, callback):
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr(settings, "WHISPER_CPU_KEEP_ALIVE_S", 60)
    monkeypatch.setattr(ra.threading, "Timer", Timer)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * 1024**3))
    monkeypatch.setattr(ra, "Path", lambda name: SimpleNamespace(is_file=lambda: False))
    cls = ra.AudioIntelligence
    for key in ("_cached_model_name", "_cached_engine", "_cached_device",
                "_last_loaded_model_name", "_last_loaded_device", "_cpu_expiry"):
        monkeypatch.setattr(cls, key, None)
    first, second = cls("base"), cls("small")
    for instance in (first, second):
        instance.engine = object()
        instance.device_used = "cpu_int8"
        instance._cache_model()
    timers[0].callback()
    assert cls._cached_engine is second.engine
    timers[1].callback()
    assert cls._cached_engine is None and cls._cached_device is None
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1024**3))
    first._cache_model()
    assert cls._cached_engine is None


def test_cpu_mode_does_not_probe_cuda(monkeypatch):
    import ctranslate2
    import faster_whisper
    monkeypatch.setattr(settings, "GPU_ACCELERATION_ENABLED", False)
    monkeypatch.setattr(settings, "WHISPER_CPU_BATCH_SIZE", 8)
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda *_: pytest.fail("CUDA probe"))
    calls = []
    monkeypatch.setattr(faster_whisper, "WhisperModel",
                        lambda name, **kw: calls.append(kw) or object())
    cls = audio.AudioIntelligence
    for key in ("_cached_model_name", "_cached_engine", "_cached_device",
                "_last_loaded_model_name", "_last_loaded_device", "_cpu_expiry"):
        monkeypatch.setattr(cls, key, None)
    monkeypatch.setattr(audio, "remote_whisper_configured", lambda: False)
    ai = cls("small")
    assert ai.try_load() and ai._batch_size == 8
    assert calls == [{"device": "cpu", "compute_type": "int8"}]


def test_diarization_reuses_wav_and_bins_turns(pcm, monkeypatch):
    from backend.services.reframer_diarizer import SpeakerDiarizer
    video, wav = pcm
    diarizer = SpeakerDiarizer()
    diarizer.available = True
    calls = []
    turn = SimpleNamespace(start=0.163, end=0.52)
    diarizer.pipeline = lambda p: calls.append(p) or SimpleNamespace(
        itertracks=lambda **kw: [(turn, None, "A")])
    assert diarizer.diarize(video, 1000) == {100: "A", 300: "A", 500: "A"}
    assert calls == [str(wav)] and wav.exists()


def test_rerun_does_not_publish_empty_or_partial_tracks(pcm, monkeypatch):
    from backend.models import JobStatus, TranscriptSegment
    from backend.services import retranscription as rt, pipeline
    video, wav = pcm
    job = SimpleNamespace(job_id="job", file_path=video, duration=1, language="en",
                          subtitle_language="es", transcript=[TranscriptSegment(
                              text="before", start=0, end=1, speaker="Speaker 2")])
    writes = []

    async def load(job_id):
        return job

    async def update(job_id, **kwargs):
        writes.append(kwargs)

    async def translate(*args, **kwargs):
        return [], "nmt"

    monkeypatch.setattr(rt.database, "_job_dir", lambda job_id: str(wav.parent))
    monkeypatch.setattr(rt.database, "load_job", load)
    monkeypatch.setattr(rt.database, "update_job_status", update)
    monkeypatch.setattr(settings, "TRANSLATION_PREFER_LLM", False)
    monkeypatch.setattr(rt.AudioIntelligence, "try_load", lambda self: True)
    monkeypatch.setattr(rt.AudioIntelligence, "transcribe", lambda *a, **kw: {"segments": []})
    with pytest.raises(ValueError, match="No speech"):
        asyncio.run(rt.retranscribe_job("job"))
    assert not writes
    monkeypatch.setattr(rt.AudioIntelligence, "transcribe", lambda *a, **kw: {
        "segments": [{"text": "after", "start_sec": 0, "end_sec": 1}], "language": "en"})
    monkeypatch.setattr(pipeline, "translate_subtitles", translate)
    with pytest.raises(ValueError, match="Translation"):
        asyncio.run(rt.retranscribe_job("job"))
    assert all("transcript" not in w for w in writes)
    job.subtitle_language = ""
    asyncio.run(rt.retranscribe_job("job"))
    assert writes[-1]["status"] == JobStatus.COMPLETE
    assert writes[-1]["transcript"][0].speaker == "Speaker 2"
    assert writes[-1]["transcript"][0].text == "after"
    assert "clips" not in writes[-1]


def test_export_before_analysis_uses_source_dimensions(monkeypatch):
    from backend.routers.clips import _export_dimensions
    from backend.services import frame_extractor
    from fastapi import HTTPException

    seen = []
    async def probe(path):
        seen.append(path)
        return {"width": 1280, "height": 720} if path == "upload" else {"width": 0, "height": 0}

    monkeypatch.setattr(frame_extractor, "get_video_metadata", probe)
    job = SimpleNamespace(file_path="upload", resolution="")
    assert asyncio.run(_export_dimensions(job)) == (1280, 720)
    job.resolution = "640x360"
    assert asyncio.run(_export_dimensions(job)) == (640, 360)
    assert seen == ["upload"]
    job.file_path, job.resolution = "audio", "0x0"
    with pytest.raises(HTTPException) as error:
        asyncio.run(_export_dimensions(job))
    assert error.value.status_code == 422


@pytest.mark.parametrize("rotation,expected", [(-90, "720x1280"), (90, "720x1280"), (180, "1280x720")])
def test_display_rotation_matches_ffmpeg_crop_input(monkeypatch, rotation, expected):
    from backend.services.frame_extractor import get_video_metadata

    async def communicate():
        stream = {"codec_type": "video", "width": 1280, "height": 720,
                  "side_data_list": [{"rotation": rotation}], "tags": {"rotate": "0"}}
        return json.dumps({"streams": [stream]}).encode(), b""

    async def process(*args, **kwargs):
        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", process)
    assert asyncio.run(get_video_metadata("phone.mp4"))["resolution"] == expected


@pytest.mark.parametrize("response,expected_calls", [("offline", 1), (404, 1), ("ambiguous", 5)])
def test_optional_framing_stops_on_host_failure_only(monkeypatch, response, expected_calls):
    import httpx
    from backend.services import reframe_vlm_judge as judge

    calls = []
    async def post(client, *args, **kwargs):
        calls.append(kwargs)
        if response == "offline":
            raise httpx.ConnectError("unreachable")
        if response == 404:
            return httpx.Response(404)
        # A single unclear answer must not drop follow-up frames.
        return httpx.Response(200, json={"response": "?" if len(calls) == 1 else "YES"})

    def extract(*args):
        Path(args[-1]).write_bytes(b"sample")
        return True

    monkeypatch.setattr(settings, "REFRAME_VLM_SPOTCHECK", True)
    monkeypatch.setattr(settings, "OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setattr(settings, "OLLAMA_PRIMARY_MODEL", "test")
    monkeypatch.setattr(judge, "_extract_cropped_frame", extract)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    plan = SimpleNamespace(crop_w=200, crop_h=300)
    score = asyncio.run(judge.vlm_spotcheck_framing(
        "video", plan, [{"start_time": 0, "end_time": 15}], max_frames=5))
    assert len(calls) == expected_calls
    assert score == (100.0 if response == "ambiguous" else None)
