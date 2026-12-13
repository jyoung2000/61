import asyncio
import json
import logging
import os
import re
import shutil
import time as _time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import httpx

from backend.config import settings
from backend.models import JobResult, JobStatus, FrameData, VideoSummary
from backend import database
from backend.services import fastjson
from backend.services.frame_extractor import (
    get_video_metadata,
    extract_frames,
    extract_frames_at_timestamps,
    extract_audio,
    frame_to_base64,
)
from backend.services.vlm_fusion import apply_fusion_to_scene, fusion_enabled
from backend.services.ai_orchestrator import AIOrchestrator
from backend.services.prompts import load_prompts
from backend.services.providers.base import build_summary_from_transcript, has_real_summary_content, AllProvidersFailedError
from backend.services.audio_analyzer import analyze_audio_energy, format_audio_energy_map

logger = logging.getLogger(__name__)

# Strong refs to fire-and-forget background tasks (e.g. editor scrub-asset
# prep) so the event loop doesn't garbage-collect them mid-run.
_BACKGROUND_TASKS: set = set()

# Project root — the directory that holds the legacy
# ``/app/clipper_config.json`` location. Kept for the migration read
# inside :func:`clipper_config_path`; live writes go to
# ``/data/logs/`` (the mounted location — see _canonical_clipper_config_path).
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def clipper_config_path() -> str:
    """Return the on-disk path for ``clipper_config.json``.

    Writes always go to ``/data/logs/clipper_config.json`` — the same
    mount-backed directory ``user_settings.json`` lives in
    (``./data/logs:/data/logs`` in docker-compose.yml), so the file
    survives ``docker compose down``, ``--no-cache`` rebuilds, and
    ``rm -rf clipai`` re-clones. ``/data/clipper_config.json`` and
    ``/app/clipper_config.json`` are checked as legacy read locations
    so existing installs auto-migrate on the next write — neither was
    actually persisted across rebuilds (``/data/`` itself isn't
    mounted; only its child dirs are), which is why users were
    losing the editorial primary + fallback spec on every full
    rebuild even though the file appeared to be on ``/data/``.

    The editorial AI's primary model env-var name
    (``OPENROUTER_EDITORIAL_MODEL``) is in ``user_settings.json``; the
    same primary in spec form plus the fallback spec live here. Both
    files share the same mount now so they persist together.
    """
    canonical = _canonical_clipper_config_path()
    # Pure-read callers want a path that exists. Prefer the canonical
    # mount-backed location; fall back to the legacy paths ONLY when
    # the canonical file hasn't been written yet (so the migration is
    # a one-shot — the next write lands in the canonical location).
    if os.path.exists(canonical):
        return canonical
    ephemeral_path = "/data/clipper_config.json"  # legacy: in-container only
    if os.path.exists(ephemeral_path):
        return ephemeral_path
    legacy_app_path = os.path.join(_PROJECT_ROOT, "clipper_config.json")
    if os.path.exists(legacy_app_path):
        return legacy_app_path
    return canonical


def _canonical_clipper_config_path() -> str:
    """The single source-of-truth write location for clipper_config.json.

    Prefers ``/data/logs/`` (volume-mounted from the host via
    docker-compose) so the file survives rebuilds. Falls back to a
    project-local ``.clipai/`` dir for non-Docker dev runs — matches
    the same resolution ``user_settings.json`` uses in
    ``backend/routers/settings.py:_resolve_data_dir``.
    """
    docker_dir = "/data/logs"
    if os.path.isdir(docker_dir) and os.access(docker_dir, os.W_OK):
        return os.path.join(docker_dir, "clipper_config.json")
    local_dir = os.path.join(_PROJECT_ROOT, ".clipai")
    os.makedirs(local_dir, exist_ok=True)
    return os.path.join(local_dir, "clipper_config.json")


def _remote_whisper_label() -> str:
    """Name the GPU that will serve remote Whisper (the paired Companion),
    e.g. ``NVIDIA GeForce RTX 4070 @ http://192.168.8.14:11500``, or ``""`` when
    remote Whisper isn't configured. Pure settings/registry read — no network."""
    try:
        from backend.services import reframer_audio as _ra
        if not _ra.remote_whisper_configured():
            return ""
        base = _ra._remote_whisper_base()
    except Exception:
        return ""
    name = ""
    try:
        from backend.services import ollama_registry as _oreg
        for h in _oreg.get_hosts():
            hb = h.url[:-len("/ollama")] if h.url.endswith("/ollama") else h.url
            if hb.rstrip("/") == base.rstrip("/") and h.gpu_name:
                name = h.gpu_name
                break
    except Exception:
        pass
    return f"{name} @ {base}" if name else base


def _ollama_host_label() -> str:
    """Name the GPU serving Ollama LLM/vision when a REMOTE host (Companion) is
    primary, e.g. 'NVIDIA GeForce RTX 4070 @ http://…:11500', else '' (local or
    cloud). Pure settings/registry read — no network."""
    try:
        from backend.services import ollama_registry as _oreg
        chain = [p.strip() for p in (getattr(settings, "AI_FALLBACK_CHAIN", "") or "").split(",") if p.strip()]
        if not chain or chain[0] != "ollama":
            return ""
        h = _oreg.primary_host()
        if h is None or _oreg.is_local_gpu_host(h.url):
            return ""
        base = h.url[:-len("/ollama")] if h.url.endswith("/ollama") else h.url
        return f"{h.gpu_name} @ {base}" if h.gpu_name else base
    except Exception:
        return ""


def _gpu_status_message() -> str:
    """Human-readable GPU status line for the live Processing Log.

    The backend logs GPU availability at startup, but the per-job log only ever
    mentioned the GPU on a CPU FALLBACK — so a healthy GPU run looked CPU-silent.
    Broadcast this positively at the stages the user actually watches, naming the
    GPU for EACH kind of work so the log can't be read as "only the 1650 is used".
    """
    enabled = bool(getattr(settings, "GPU_ACCELERATION_ENABLED", False))
    name = ""
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            name = _torch.cuda.get_device_name(0)
    except Exception:
        name = ""
    if enabled and name:
        remote_whisper = _remote_whisper_label()
        remote_ai = _ollama_host_label()
        # Everything that must stay local (the source video lives on the server).
        local_part = (f"Video decode, frame extraction, subject detection and encoding "
                      f"run on the server GPU ({name})")
        # Offloaded AI stages, named so the log matches the header chip.
        remote_bits = []
        if remote_ai:
            remote_bits.append(f"AI vision + text run on the Companion GPU ({remote_ai})")
        if remote_whisper:
            remote_bits.append(f"Whisper transcription runs on the Companion GPU ({remote_whisper})")
        if remote_bits:
            return f"GPU acceleration active: {local_part}; " + "; ".join(remote_bits) + "."
        return (f"GPU acceleration active: {name} — video decode, subject detection, "
                "and Whisper transcription run on the GPU.")
    if enabled:
        return ("GPU acceleration is enabled, but no CUDA device is visible — "
                "stages will run on CPU (much slower).")
    return "GPU acceleration is OFF — all stages run on CPU."


def _build_compute_summary(engine, perception) -> dict:
    """Snapshot which device each pipeline stage actually used.

    Read by the frontend's Analysis-page Compute card. Three stages
    covered because each picks GPU vs CPU independently and can
    silently fall to CPU for different reasons:

      * ``frame_extract`` — FFmpeg ``-hwaccel cuda`` for video decode.
        Pulled from ``frame_extractor.LAST_EXTRACTION_LABEL`` which is
        the strategy label of the successful extraction
        (``GPU+scene`` / ``CPU+interval`` / …).
      * ``yolo_world`` — the reframer's scene-aware subject detector.
        Reads ``perception.face_detector._yolo_device`` (set at
        FaceDetector __init__ time via the picker we just instrumented).
      * ``whisper`` — speech transcription via CTranslate2. Reads
        the engine's stashed ``_perceiver_audio_device`` (already
        captured by the engine for GUI display).

    Missing stages are simply omitted — the frontend hides any row
    it doesn't get.

    Shape: ``{stage: {"device": "cuda:0"|"cpu"|..., "detail": str}}``.
    """
    summary: dict = {}

    # Frame extraction
    try:
        from backend.services import frame_extractor
        label = getattr(frame_extractor, "LAST_EXTRACTION_LABEL", None)
        if label:
            on_gpu = label.startswith("GPU")
            summary["frame_extract"] = {
                "device": "cuda:0" if on_gpu else "cpu",
                "detail": f"ffmpeg strategy: {label}",
            }
    except Exception:
        pass

    # Face detection (YuNet + YOLO-World). Reads the plain telemetry the
    # perceiver stashes on the RESULT — the old ``perception.face_detector``
    # attribute was never attached to the result object, so this row
    # silently never appeared in the Compute card (the reported bug: "face
    # detection does not show on the GPU pipeline diagnostic indicator").
    try:
        det_dev = getattr(perception, "detection_device", None)
        rem = int(getattr(perception, "detection_remote_frames", 0) or 0)
        loc = int(getattr(perception, "detection_local_frames", 0) or 0)
        if det_dev is not None or rem or loc:
            if rem and rem >= loc:
                summary["face_detection"] = {
                    "device": "cuda:companion",
                    "detail": (f"YuNet + YOLO-World offloaded to the Companion "
                               f"GPU ({rem} frames remote, {loc} local fallback)"),
                }
            else:
                # ``det_dev`` is ultralytics-style: the CUDA device INDEX (0,
                # 1, ...) or the string 'cpu'. ``bool(0)`` is False, so the
                # old truthiness check reported a GPU detector running on
                # cuda:0 as "cpu" and fired the scary CPU-fallback warning.
                on_gpu = det_dev is not None and str(det_dev) != "cpu"
                _tail = f" ({rem} frames via Companion)" if rem else ""
                summary["face_detection"] = {
                    "device": "cuda:0" if on_gpu else "cpu",
                    "detail": "YuNet + YOLO-World scene-aware subject "
                              f"detector{_tail}",
                }
    except Exception:
        pass

    # Whisper
    try:
        whisper_dev = getattr(engine, "_perceiver_audio_device", None)
        if whisper_dev:
            # device_used strings look like "cuda_float16" / "cpu_int8" /
            # "cpu_int8_base" — or "remote" when an OpenAI-compatible LAN
            # server (e.g. the GPU Companion) served the transcription.
            _eff_model = getattr(engine, "_perceiver_audio_model", None)
            _req_model = getattr(engine, "_perceiver_audio_model_requested", None)
            if whisper_dev == "remote":
                try:
                    from backend.services import reframer_audio as _ra
                    _remote_url = _ra._remote_whisper_base()
                except Exception:
                    _remote_url = (getattr(settings, "WHISPER_REMOTE_URL", "") or "").strip()
                summary["whisper"] = {
                    "device": "remote",
                    "model": _eff_model or "",
                    "requested_model": _req_model or "",
                    "detail": (f"{_eff_model} via remote Whisper ({_remote_url})"
                               if _eff_model else f"remote Whisper ({_remote_url})"),
                }
            else:
                on_gpu = whisper_dev.startswith("cuda")
                compute_type = whisper_dev.split("_", 1)[1] if "_" in whisper_dev else ""
                # Report the EFFECTIVE model that actually loaded (post any VRAM
                # downgrade) so the active config can't disagree with what ran.
                _detail = f"CTranslate2 {compute_type}".strip() if compute_type else "CTranslate2"
                if _eff_model:
                    _detail = f"{_eff_model} ({_detail})"
                    if _req_model and _req_model != _eff_model:
                        _detail += f" — downgraded from requested '{_req_model}'"
                summary["whisper"] = {
                    "device": "cuda:0" if on_gpu else "cpu",
                    "model": _eff_model or "",
                    "requested_model": _req_model or "",
                    "detail": _detail,
                }
    except Exception:
        pass

    return summary


def _vram_snapshot(stage: str, job_id=None):
    """Per-stage VRAM ledger entry (audit Phase 3.5). Never raises."""
    try:
        from backend.services.vram_ledger import snapshot
        snapshot(stage, job_id)
    except Exception:
        pass


def _log_gpu_memory(job_id: str, label: str):
    """Log current GPU memory state for VRAM debugging."""
    try:
        import torch
        if torch.cuda.is_available():
            free_mb, total_mb = [x / (1024 * 1024) for x in torch.cuda.mem_get_info()]
            used_mb = total_mb - free_mb
            logger.info(
                "[%s] GPU VRAM [%s]: %.0f MB used / %.0f MB total (%.0f MB free)",
                job_id, label, used_mb, total_mb, free_mb,
            )
    except Exception:
        pass  # Non-critical — don't break pipeline if GPU query fails


async def _release_whisper_vram(job_id: str):
    """Release the reframer's cached Whisper engine so the VLM can use the GPU.

    On a 4GB GTX 1650, faster-whisper occupies ~800MB. The reframer caches
    its faster-whisper engine on ``AudioIntelligence._cached_engine``; dropping
    that reference plus a CUDA cache flush hands the GPU to Ollama's VLM.

    Skipped when transcription ran on a REMOTE Whisper server and no local
    engine was ever loaded — there is nothing on the local GPU to release,
    and the skip saves the model reload the serialization dance costs.
    """
    try:
        import gc

        try:
            from backend.services.reframer_audio import AudioIntelligence
            if str(AudioIntelligence._cached_device).startswith("cpu"):
                AudioIntelligence.release_cpu_cache()
                return
            if (AudioIntelligence._cached_engine is None
                    and AudioIntelligence._last_loaded_device == "remote"):
                logger.info(
                    "[%s] Whisper VRAM release skipped — transcription ran on "
                    "the remote server; the local GPU was never loaded", job_id)
                return
        except Exception:
            pass

        # Step 1: Drop the reframer's cached faster-whisper engine.
        try:
            from backend.services.reframer_audio import AudioIntelligence
            if getattr(AudioIntelligence, "_cached_engine", None) is not None:
                AudioIntelligence._cached_engine = None
                AudioIntelligence._cached_model_name = None
                AudioIntelligence._cached_device = None
                logger.info("[%s] Reframer Whisper engine cache cleared", job_id)
            else:
                logger.debug("[%s] No cached Whisper engine to release", job_id)
        except Exception as e:
            logger.debug("[%s] Whisper cache clear skipped: %s", job_id, e)

        # Step 2: Force Python GC (releases CTranslate2 C++ objects).
        gc.collect()
        gc.collect()

        # Step 3: Force a PyTorch CUDA cache flush.
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)
                free_mb, total_mb = [x / (1024 * 1024) for x in torch.cuda.mem_get_info()]
                reserved = torch.cuda.memory_reserved() / 1024 / 1024
                logger.info(
                    "[%s] Whisper VRAM released — %.0f MB free / %.0f MB total "
                    "(PyTorch reserved: %.0fMB)",
                    job_id, free_mb, total_mb, reserved,
                )
                if reserved > 100:
                    torch.cuda.empty_cache()
                    gc.collect()
                    torch.cuda.empty_cache()
        except ImportError:
            pass
        except Exception as e:
            logger.debug("[%s] PyTorch cleanup skipped: %s", job_id, e)

        gc.collect()
        logger.info("[%s] Whisper unloaded from VRAM — GPU free for the VLM", job_id)

    except Exception as e:
        logger.warning("[%s] VRAM release error: %s", job_id, e)


async def _free_editorial_vram_before_local_clips(job_id: str, orchestrator) -> None:
    """Evict the editorial Ollama LLM before LOCAL clip detection loads its
    vision model, so the two never share a 4 GB GPU.

    In Offline Mode the pipeline runs the editorial AI (polish → translate →
    summary) on a local Ollama LLM (qwen2.5:3b ≈ 2.3 GB) and then detects clips
    with a local Ollama vision model (moondream ≈ 1.7 GB). On a GTX 1650 4 GB
    both can't be resident at once. The editorial stages are finished by the
    time clip detection starts, so unload the editorial model now (keep_alive=0)
    and flush the torch allocator — the vision model then loads into a clean GPU
    instead of racing Ollama's lazy LRU eviction (which can spill to CPU/OOM).

    No-op when clip detection is running in the cloud, or when there's no local
    Ollama model loaded. Best-effort: never blocks the pipeline.
    """
    if settings.resolve_ai_source("clip") != "local":
        return
    # A remote high-VRAM Ollama host (Companion) holds the editorial LLM and
    # the clip vision model side by side — and the post-clip Auto-SEO needs
    # the editorial model again minutes from now, so unloading it here only
    # buys a 60-150 s cold reload. The handoff below exists solely for the
    # shared 4 GB local card.
    # ≥7 GB matches the overlap gates in _run_analysis_inner — the same
    # threshold that may still have translate/summary in flight on this host
    # when the clip stage starts, so evicting here would be actively harmful.
    try:
        from backend.services import ollama_registry as _oreg
        if await _oreg.remote_primary_vram_gb_resolved() >= 7.0:
            logger.info(
                "[%s] Skipping pre-clip editorial unload — remote Ollama host "
                "has VRAM headroom (editorial model stays resident for SEO)",
                job_id)
            return
    except Exception:
        pass
    try:
        if orchestrator is not None and hasattr(orchestrator, "unload_local_models"):
            await asyncio.wait_for(orchestrator.unload_local_models(), timeout=15)
            logger.info(
                "[%s] Editorial Ollama model unloaded — GPU freed for the local "
                "clip-detection vision model", job_id,
            )
    except asyncio.TimeoutError:
        logger.warning("[%s] Editorial model unload timed out — proceeding", job_id)
    except Exception as e:
        logger.debug("[%s] Editorial model unload skipped: %s", job_id, e)

    try:
        import gc

        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass
    except Exception as e:
        logger.debug("[%s] pre-clip torch cleanup skipped: %s", job_id, e)

    # Let the CUDA driver reclaim the freed VRAM across containers (the app and
    # Ollama share one GPU) before the vision model asks for it.
    await asyncio.sleep(1)


def _hybrid_split_candidate_windows(translated_cues, total_s: float):
    """Time windows around the translated cues that the readability enforcer
    could actually SPLIT — the only cues whose tier-A (Whisper-EN) word timing
    changes the rendered output. Cues comfortably under the CPS/duration/length
    limits never split, so their word timing (tier B, source-pause projection)
    is the same fallback every remote-Whisper/timeout run already ships.

    Deliberately a SUPERSET (0.8× thresholds + alignment margin padding) so no
    real split candidate is missed. Returns:
      []    — no candidates: skip the reference pass entirely;
      None  — candidates cover >60 % of the timeline: window buys nothing,
              run the classic full pass;
      list  — merged [(start_s, end_s), …] windows to decode.
    """
    try:
        max_cps = float(getattr(settings, "SUBTITLE_MAX_CPS", 20.0))
        max_dur_s = int(getattr(settings, "SUBTITLE_MAX_DURATION_MS", 9000)) / 1000.0
        max_line = int(getattr(settings, "SUBTITLE_MAX_CHARS_PER_LINE", 42))
        pad = float(getattr(settings, "HYBRID_ALIGN_MARGIN_S", 2.0)) + 1.0
        spans = []
        for c in translated_cues or []:
            txt = (c.get("text") if isinstance(c, dict)
                   else getattr(c, "text", "")) or ""
            # A cue that already carries REAL word timestamps never consumes
            # tier-A projection (project_word_timings skips worded cues), so
            # decoding its window buys nothing. On the whisper-native path
            # most cues arrive worded, and counting them here both inflated
            # the windows and — past the 60% coverage bail — forced a FULL
            # duplicate reference decode whose output was then discarded.
            _w = c.get("words") if isinstance(c, dict) else getattr(c, "words", None)
            if _w:
                continue
            start = c.get("start") if isinstance(c, dict) else getattr(c, "start", None)
            end = c.get("end") if isinstance(c, dict) else getattr(c, "end", None)
            if start is None or end is None:
                continue
            start, end = float(start), float(end)
            dur = max(0.01, end - start)
            if (len(txt) / dur > 0.8 * max_cps
                    or dur > 0.8 * max_dur_s
                    or len(txt) > 1.6 * max_line):
                spans.append((max(0.0, start - pad), end + pad))
        if not spans:
            return []
        spans.sort()
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1] + 0.5:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if total_s > 0:
            merged = [[a, min(b, total_s)] for a, b in merged if a < total_s]
            coverage = sum(b - a for a, b in merged)
            if coverage > 0.6 * total_s:
                return None
        return [(a, b) for a, b in merged]
    except Exception:
        return None  # any surprise → classic full pass (legacy behavior)


def _transcript_fingerprint(segments, speaker_timeline, language) -> str:
    """Stable identity of a (transcript, diarization, language) triple.

    Used by the early-translation overlap: the chain that runs mid-face-loop
    snapshots its inputs; at engine completion the main flow only ADOPTS the
    early result when the engine's final fields hash identically — any
    divergence (sequential Whisper fallback, post-join edits) discards the
    early work and re-runs the proven serial path. Fail-soft: an unhashable
    surprise returns a unique token so adoption can never false-match."""
    import hashlib
    try:
        h = hashlib.sha256()
        for s in (segments or []):
            g = (lambda k: s.get(k) if isinstance(s, dict)
                 else getattr(s, k, None))
            h.update(repr((round(float(g("start") or g("start_sec") or 0.0), 3),
                           round(float(g("end") or g("end_sec") or 0.0), 3),
                           g("text") or "")).encode("utf-8", "replace"))
        h.update(repr(speaker_timeline).encode("utf-8", "replace"))
        h.update(str(language or "").lower().encode("utf-8", "replace"))
        return h.hexdigest()
    except Exception:
        import uuid
        return f"unfingerprintable-{uuid.uuid4()}"


def _whisper_native_translate_segments(video_path: str, source_lang: str,
                                       glossary: dict | None = None,
                                       source_segments: list | None = None,
                                       windows: list | None = None,
                                       local_fallback: bool = True) -> list:
    """Run Whisper's native audio→English translate task (offline, no LLM).

    Returns a list of ``TranscriptSegment`` (English, with Whisper's own
    audio-aligned timing), or ``[]`` when unavailable. Synchronous — Whisper is
    blocking, so call it via ``asyncio.to_thread``. Loads the configured Whisper
    model (reusing the cached engine when present; ``try_load`` / the translate
    method handle the GPU→CPU fallback on low-VRAM cards).

    This is the preferred offline path for non-English → English (matches
    repo-60): a single ASR-translate pass that avoids the transcribe-then-
    translate double-error and never touches an LLM. The AI model only polishes
    the result downstream.

    Whisper's translate task does NOT diarize, so each English cue is assigned
    the speaker of the diarized ``source_segments`` cue it overlaps most (both
    are wall-clock timestamps from the same audio); it falls back to
    ``"Speaker 1"`` when no source overlap is found.
    """
    from backend.services.reframer_audio import AudioIntelligence
    from backend.models import TranscriptSegment

    model_name = (getattr(settings, "WHISPER_MODEL", "small") or "small")
    # Was the engine already loaded? If so, try_load reuses it and the translate
    # pass needs only inference VRAM (no reload), so it can stay on the GPU at a
    # lower free-VRAM floor — the whole point of reuse on small cards.
    _was_cached = getattr(AudioIntelligence, "_cached_engine", None) is not None
    ai = AudioIntelligence(model_name=model_name)
    # NOTE: no force_local here — whisper_translate() itself swaps a
    # remote-selected engine for the local ladder (the native translate
    # task needs a real local model; remote servers only guarantee
    # /v1/audio/transcriptions).
    if not ai.try_load():
        logger.warning("Whisper native translate: engine failed to load (model=%s)", model_name)
        return []
    # Non-default kwargs are passed only when set so engines (and test fakes)
    # that predate them keep working on the classic full-file path.
    _wt_kwargs = {}
    if windows:
        _wt_kwargs["windows"] = windows
    if not local_fallback:
        _wt_kwargs["local_fallback"] = False
    raw = ai.whisper_translate(video_path, source_lang=source_lang,
                               reuse_loaded=_was_cached, **_wt_kwargs)
    if not raw:
        return []

    # Force any leaked source-term → target-term glossary fixes into the English
    # output (best-effort; reuses the NMT post-processor). Whisper translated
    # straight from audio, so there is no aligned per-cue source text — we treat
    # the English line as both sides, which only swaps source terms that leaked.
    try:
        from backend.services.nmt_translator import apply_glossary
    except Exception:
        apply_glossary = None

    # Index the diarized source cues (start, end, speaker) so each translated
    # cue can inherit a speaker label by max time-overlap.
    src_spans = []
    for s in (source_segments or []):
        ss = s.get("start") if isinstance(s, dict) else getattr(s, "start", None)
        se = s.get("end") if isinstance(s, dict) else getattr(s, "end", None)
        sp = s.get("speaker") if isinstance(s, dict) else getattr(s, "speaker", None)
        if ss is not None and se is not None and sp:
            src_spans.append((float(ss), float(se), sp))

    def _speaker_for(a, b):
        best, best_ov = "Speaker 1", 0.0
        for (ss, se, sp) in src_spans:
            ov = min(b, se) - max(a, ss)
            if ov > best_ov:
                best_ov, best = ov, sp
        return best

    out: list = []
    for seg in raw:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        if glossary and apply_glossary:
            try:
                txt = apply_glossary(txt, txt, glossary)
            except Exception:
                pass
        start = float(seg.get("start_sec", seg.get("start", 0.0)) or 0.0)
        end = float(seg.get("end_sec", seg.get("end", 0.0)) or 0.0)
        # Carry Whisper's WORD timestamps through. Whisper-native emits a few
        # long, multi-sentence cues; the downstream sentence resegmentation uses
        # these word times to split them at ACCURATE boundaries (instead of the
        # char-length proportional guess it falls back to with no word timing).
        # Carry the decode's confidence too: avg_logprob drives the quiet-cue
        # redecode and the [UNRELIABLE ASR] translation marks. A measured run's
        # diagnostic showed only 19/293 cues carrying it — every main-decode
        # cue lost its confidence RIGHT HERE, leaving both passes inert.
        def _f(key):
            try:
                v = seg.get(key)
                return round(float(v), 3) if v is not None else None
            except (TypeError, ValueError):
                return None
        out.append(TranscriptSegment(
            text=txt, start=start, end=end, speaker=_speaker_for(start, end),
            words=seg.get("words") or None,
            avg_logprob=_f("avg_logprob"),
            no_speech_prob=_f("no_speech_prob")))
    return out


def _gpu_free_vram_gb() -> float:
    """Free CUDA VRAM in GiB (0.0 when there's no GPU / torch is unavailable)."""
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes / 1_073_741_824
    except Exception:
        pass
    return 0.0


def _adaptive_reframer_sample_cap(base_cap: int, job_id: str = "") -> int:
    """Scale the face/motion sample cap to the LOCAL GPU that does the per-frame
    work.

    The perceiver's cost scales with the sample count, and the vision offload
    moves ONLY the strided YOLO-World call — YuNet faces, u2net saliency, and
    Farneback motion run locally on EVERY sampled frame regardless. So the local
    card is the per-frame floor and the right governor: a capable card affords
    more samples (finer reframing) at comparable wall time; a weak card stays at
    the baseline, because inflating its sample count would only pile on the local
    YuNet/saliency/motion work the offload can't remove (slower, not better).

    Governor is LOCAL TOTAL VRAM (stable; free VRAM misreads while Whisper/Ollama
    are resident), with a name override for weak mobile chips. A modest offload
    boost applies only ABOVE the weak tier — it buys coverage, never speed, so a
    weak card is never pushed past its own floor. Degrades to ``base_cap`` when
    torch / nvidia-smi are unavailable."""
    base = max(300, int(base_cap))
    try:
        total_mb = 0
        try:
            from backend.services.vram_ledger import _query_vram
            _v = _query_vram()
            if _v is not None:
                total_mb = int(_v[1])
        except Exception:
            total_mb = 0
        name = ""
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0) or ""
                if total_mb <= 0:
                    total_mb = int(torch.cuda.mem_get_info()[1] / (1024 * 1024))
        except Exception:
            pass
        gb = (total_mb / 1024.0) if total_mb > 0 else 0.0

        # LOCAL capability tier (per-frame floor lives here).
        if gb <= 0.0:
            mult = 1.0                 # unknown / CPU → conservative baseline
        elif gb < 5.0:
            mult = 1.0                 # ≤4 GB (GTX 1650) → WEAK baseline
        elif gb < 7.0:
            mult = 1.5                 # ~6 GB (2060/3050)
        elif gb < 11.0:
            mult = 2.2                 # 8-10 GB (3070/4060 Ti)
        else:
            mult = 3.0                 # ≥12 GB (4070/3090-class local)
        # Belt-and-suspenders: force WEAK for known weak chips even if VRAM
        # misreads (some mobile parts over-report).
        if any(w in name for w in ("GTX 1650", "GTX 1050", "GTX 1630",
                                   "MX", "P400", "T400", "T600")):
            mult = min(mult, 1.0)

        cap = base * mult

        ceiling = int(getattr(settings, "REFRAMER_SAMPLE_CAP_CEILING", 4200))
        cap = max(300, int(round(min(cap, float(ceiling)))))
        if job_id:
            logger.info(
                "[%s] Adaptive reframer cap: %d samples (local GPU=%s, %.1f GB, "
                "mult=%.2f, base=%d)",
                job_id, cap, name or "unknown", gb, mult, base)
        return cap
    except Exception:
        return base


def _early_translation_overlap_allowed(polish_only: bool = False) -> bool:
    """Whether to start translation DURING the face loop.

    The overlap hides wall-clock ONLY when the CPU has spare capacity. On a weak,
    single-box setup the translation chain (resegment/sanitize/glossary/LLM
    batching — all CPU + Python GIL) starves the concurrent local face loop:
    measured on a GTX 1650, perceive went 5.4→12.6 min with the overlap on, for
    zero net total-time gain (the face loop and its GPU feed sit behind the GIL).
    So the overlap AUTO-DISABLES on weak local GPUs; translation then runs right
    after the face loop, which keeps full speed. Config flag force-defers
    everywhere. Fail-open (allow) when the GPU can't be read.

    ``polish_only`` (source == target, no translation pass): the chain is a
    different animal — no resegmentation, no glossary machinery, just polish
    batches awaiting the REMOTE Companion LLM over HTTP. That's idle await,
    not GIL pressure, so the weak-GPU deferral is skipped. The measured cost
    of NOT overlapping: a 10-min en→en job spent 9 min polishing serially
    AFTER an 8-min face loop it could have hidden behind."""
    try:
        if not bool(getattr(settings, "TRANSLATION_EARLY_OVERLAP", True)):
            return False
        if polish_only:
            return True
        name = ""
        total_mb = 0
        try:
            from backend.services.vram_ledger import _query_vram
            _v = _query_vram()
            if _v is not None:
                total_mb = int(_v[1])
        except Exception:
            total_mb = 0
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0) or ""
                if total_mb <= 0:
                    total_mb = int(torch.cuda.mem_get_info()[1] / (1024 * 1024))
        except Exception:
            pass
        if any(w in name for w in ("GTX 1650", "GTX 1050", "GTX 1630",
                                   "MX", "P400", "T400", "T600")):
            return False
        gb = (total_mb / 1024.0) if total_mb > 0 else 0.0
        if 0.0 < gb < 5.5:          # weak / budget card → prioritise the face loop
            return False
        return True
    except Exception:
        return True


def _whisper_engine_cached() -> bool:
    """True when the reframer's Whisper engine is still loaded (so a Whisper-
    native translate can REUSE it with no second load). The analyze stage keeps
    it loaded — instead of releasing it early — exactly when an English translate
    is pending, so this is the signal that reuse is possible."""
    try:
        from backend.services.reframer_audio import AudioIntelligence
        return getattr(AudioIntelligence, "_cached_engine", None) is not None
    except Exception:
        return False


async def _get_whisper_en_timing_reference(
    video_path: str, source_lang: str, source_segments: list, job_id: str,
    translated_cues: list | None = None,
) -> list:
    """Run a Whisper-native English pass PURELY as a timing reference for the
    hybrid word-timing projection (its TEXT is never used — only ``.words``).

    With ``translated_cues`` provided (and HYBRID_WHISPER_REF_WINDOWED on),
    only the time windows around cues the readability enforcer could actually
    split are decoded — typically 10-20 % of the audio instead of a full
    second ASR pass over the whole video (the audit's single biggest
    translation-path cost, ~8-10 min on a 24-min video). Cues outside the
    windows keep tier-B timing, which is only ever consumed when a cue
    splits — so the rendered output is unchanged for them.

    Gated on VRAM: only runs when the transcription engine is still cached (free
    reuse) or enough VRAM is free; otherwise returns ``[]`` so the caller
    degrades to tier B. Fail-soft on timeout / OOM / any error — never blocks the
    job, never eats the CPU path."""
    if not getattr(settings, "HYBRID_WORD_TIMING_ENABLED", True):
        return []
    if not video_path:
        return []
    # Companion path: when the paired remote Whisper advertises the translate
    # task, the reference pass runs on THAT GPU (~40× realtime — the same rig
    # transcribed a full 24-min episode in 34 s), needing neither local VRAM
    # nor a cached local engine. The local gates below only protect the local
    # decode path — a real run skipped here at "2.9 GB free < 3.0 floor" and
    # shipped tier-B timing its Companion could have upgraded for ~40 s.
    _remote_translate = False
    try:
        from backend.services.reframer_audio import (
            remote_whisper_configured, remote_whisper_supports_translate)
        _remote_translate = bool(
            remote_whisper_configured() and remote_whisper_supports_translate())
    except Exception:
        _remote_translate = False
    cached = _whisper_engine_cached()
    free_gb = _gpu_free_vram_gb()
    floor = float(getattr(settings, "HYBRID_WHISPER_REF_MIN_FREE_GB", 3.0))
    if not _remote_translate and not cached and free_gb < floor:
        logger.info(
            "[%s] Hybrid timing: skipping Whisper-EN reference (engine not cached, "
            "only %.1f GB free < %.1f GB floor) — degrading to tier B",
            job_id, free_gb, floor)
        return []
    timeout = float(getattr(settings, "HYBRID_WHISPER_REF_TIMEOUT_S", 1800.0))
    # A full SECOND Whisper pass over the whole video only helps if it FINISHES.
    # The native translate task runs on the LOCAL engine (the remote Companion
    # endpoint only transcribes), so on a long video + a weak local card it
    # blows through the timeout and degrades to tier B anyway — burning the whole
    # timeout budget for nothing. Estimate the local runtime from the audio
    # length and skip the doomed pass up front: same tier-B result, no wasted
    # wait. Short videos (where it can finish and buy tier-A timing) still run.
    audio_s = 0.0
    for _s in (source_segments or []):
        _e = _s.get("end") if isinstance(_s, dict) else getattr(_s, "end", None)
        if _e is not None:
            try:
                audio_s = max(audio_s, float(_e))
            except (TypeError, ValueError):
                pass
    # Windowed reference: decode only around split-candidate cues. [] means
    # nothing can split — the whole pass would produce word timing no cue
    # ever renders, so skip it outright. None means window coverage is so
    # high the classic full pass is the better deal.
    windows = None
    if translated_cues and getattr(settings, "HYBRID_WHISPER_REF_WINDOWED", True):
        windows = _hybrid_split_candidate_windows(translated_cues, audio_s)
        if windows == []:
            logger.info(
                "[%s] Hybrid timing: no split-candidate cues — skipping the "
                "Whisper-EN reference (tier-A timing would never render)",
                job_id)
            return []
        if windows:
            logger.info(
                "[%s] Hybrid timing: windowed Whisper-EN reference — %d "
                "window(s), %.0fs of %.0fs audio (%.0f%%)",
                job_id, len(windows), sum(e - s for s, e in windows), audio_s,
                100.0 * sum(e - s for s, e in windows) / max(1.0, audio_s))
    # Estimate the decode cost from what will actually be decoded — the
    # windowed subset when active, else the whole file. Long videos that
    # used to skip (full pass would blow the timeout) can now afford the
    # short windowed pass: MORE tier-A timing than before, not less.
    decode_s = sum(e - s for s, e in windows) if windows else audio_s
    speedup = float(getattr(settings, "HYBRID_LOCAL_TRANSLATE_SPEEDUP", 2.5))
    if _remote_translate:
        speedup = 0.0  # remote Companion decode — the local estimator is moot
        logger.info(
            "[%s] Hybrid timing: Whisper-EN reference will run on the remote "
            "Companion (translate task advertised)", job_id)
    if decode_s > 0 and speedup > 0 and (decode_s / speedup) > timeout:
        logger.info(
            "[%s] Hybrid timing: skipping Whisper-EN reference — est. local "
            "runtime ~%.0fs for %.0fs of audio exceeds the %.0fs timeout "
            "(would time out and degrade to tier B anyway) — degrading now, "
            "saving the wait", job_id, decode_s / speedup, decode_s, timeout)
        return []
    try:
        # When the pass runs because the REMOTE host advertised translate,
        # forbid the local fallback: this call bypassed the local VRAM gates
        # on the promise of Companion compute, so a local retry is unbounded
        # (the observed failure: NameError in the remote guard → local CPU
        # full-file decode, 25.5 min, tier A still 0).
        ref = await asyncio.wait_for(
            asyncio.to_thread(
                _whisper_native_translate_segments, video_path, source_lang,
                None, source_segments, windows, not _remote_translate),
            timeout=timeout,
        )
        logger.info(
            "[%s] Hybrid timing: Whisper-EN reference ready (%d cue(s), reuse=%s%s)",
            job_id, len(ref or []), cached,
            f", windowed×{len(windows)}" if windows else "")
        return ref or []
    except asyncio.TimeoutError:
        logger.warning(
            "[%s] Hybrid timing: Whisper-EN reference timed out (%.0fs) — "
            "degrading to tier B", job_id, timeout)
        return []
    except Exception as e:
        logger.warning(
            "[%s] Hybrid timing: Whisper-EN reference failed (%s) — degrading to "
            "tier B", job_id, e)
        return []
    finally:
        # This decode RE-WARMED the Companion sidecar seconds after the
        # LLM-phase release, and nothing released it again — whisper's ~3-4 GB
        # sat resident through the entire translate loop and CPU-spilled the
        # 12B to 22% residency (batches at 45-320s instead of ~30s). The
        # reference is the LAST whisper work of the job; hand the VRAM back
        # the moment the decode ends, whatever the outcome. Fire-and-forget:
        # a 409 (some other decode is live) or an old Companion just no-ops.
        if _remote_translate:
            try:
                from backend.services.reframer_audio import remote_whisper_release
                await asyncio.to_thread(remote_whisper_release)
            except Exception:
                pass


def _timeline_coverage_s(segments) -> float:
    """Total seconds of timeline covered by the cues, merging overlaps.

    Used to compare how much of the audio a translation actually covers. Whisper's
    audio→English *translate* task skips/merges non-speech (especially singing),
    so on music/lyric-heavy videos it can cover far less of the timeline than the
    source transcription did — leaving big untranslated gaps. Comparing coverage
    catches that so we can prefer dense offline NMT instead."""
    spans = []
    for s in (segments or []):
        if isinstance(s, dict):
            a = s.get("start", s.get("start_sec"))
            b = s.get("end", s.get("end_sec"))
        else:
            a = getattr(s, "start", getattr(s, "start_sec", None))
            b = getattr(s, "end", getattr(s, "end_sec", None))
        if a is None or b is None:
            continue
        a, b = float(a), float(b)
        if b > a:
            spans.append((a, b))
    if not spans:
        return 0.0
    spans.sort()
    total = 0.0
    cur_s, cur_e = spans[0]
    for a, b in spans[1:]:
        if a <= cur_e:
            cur_e = max(cur_e, b)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = a, b
    total += cur_e - cur_s
    return total


def _resolve_translation_model_override(orchestrator) -> Optional[str]:
    """The dedicated translation model for the ACTIVE editorial provider, or
    None when it isn't set or already equals the editorial model.

    Lets the LLM-first translation use OLLAMA_TRANSLATION_MODEL /
    OPENROUTER_TRANSLATION_MODEL (e.g. qwen3:4b-instruct-2507) while editorial /
    SEO / summaries keep the fast editorial model."""
    try:
        info = orchestrator.get_editorial_model_info() if orchestrator else {}
        prov = (info.get("provider") or "").lower()
        editorial = (info.get("model") or "").strip()
    except Exception:
        prov, editorial = "", ""
    if prov == "ollama":
        xlate = (getattr(settings, "OLLAMA_TRANSLATION_MODEL", "") or "").strip()
    elif prov == "openrouter":
        xlate = (getattr(settings, "OPENROUTER_TRANSLATION_MODEL", "") or "").strip()
    else:
        xlate = ""
    if not xlate or xlate == editorial:
        return None
    return xlate


def _resolve_polish_model_override(orchestrator) -> Optional[str]:
    """The model subtitle polishing should run on.

    Polishing belongs to the SUBTITLE pipeline, so by default it runs on the
    dedicated translation model (the multilingual model that also translates the
    subtitles) — making the translation AI the single brain that owns subtitles
    end-to-end, while the editorial model stays reserved for SEO + summaries.
    Returns None (→ editorial model, legacy behavior) when the flag is off or no
    separate translation model is configured."""
    # Explicit polish model (the "Recommended for subtitle polish" picker,
    # audit Phase 4.2) outranks the translation-model default.
    explicit = (getattr(settings, "SUBTITLE_POLISH_MODEL", "") or "").strip()
    if explicit:
        return explicit
    if not getattr(settings, "SUBTITLE_POLISH_USES_TRANSLATION_MODEL", True):
        return None
    return _resolve_translation_model_override(orchestrator)


def _llm_translation_model_is_large(orchestrator) -> bool:
    """True when the configured LLM translation model is a LARGE model (>=
    TRANSLATION_LARGE_MODEL_MIN_PARAMS_B, e.g. gemma3:12b). A large model's raw
    translation is already professional MTPE-grade output, so the redundant —
    and slow — post-edit over it can be skipped. Fail-soft: returns False (keep
    the post-edit) on any resolution error."""
    try:
        model = _resolve_translation_model_override(orchestrator) or ""
        if not model:
            # No DEDICATED override — translate_via_llm then uses the active
            # editorial model itself, so size THAT. The resolver returns None
            # when the override EQUALS the editorial model (e.g. editorial
            # auto-selected gemma3:12b too), and gating on "" here made a
            # 12B-translated track pay a redundant 793 s 12B post-edit.
            try:
                info = orchestrator.get_editorial_model_info() if orchestrator else {}
                if (info.get("provider") or "").lower() in ("ollama", "openrouter"):
                    model = (info.get("model") or "").strip()
            except Exception:
                model = ""
        if not model:
            return False
        from backend.services.local_models import _parse_params_b
        params = _parse_params_b(model)
        return params is not None and params >= float(
            getattr(settings, "TRANSLATION_LARGE_MODEL_MIN_PARAMS_B", 10.0))
    except Exception:
        return False


def recheck_translated_readability(segments):
    """Post-translation CPS / line-length re-check.

    Translation changes character density dramatically (a CJK → English pass
    typically doubles the line length), so cues that were readable in the
    source language can come back over 20 CPS or 42 chars/line. Re-run the
    ``subtitle_formatter`` pass on the TRANSLATED text so those cues are
    re-split/re-wrapped.

    The main pipeline already runs its own iterative post-translation
    enforcement (step (c cont.) in ``_background_post_processing``), AFTER the
    1:1 source↔draft MT post-edit — so this helper is NOT called inside
    ``translate_subtitles`` (re-splitting there would break that alignment).
    It exists for the paths that persist ``translate_subtitles`` output
    directly — the manual re-translate endpoint — so they can't ship an
    unreadable translated track. Fail-soft: any error returns the input
    unchanged.
    """
    if not segments:
        return segments
    if not bool(getattr(settings, "SUBTITLE_POST_TRANSLATION_CPS_RECHECK", True)):
        return segments
    try:
        from backend.services.subtitle_formatter import enforce_readability
        from backend.models import TranscriptSegment as _TS
        models = []
        for t in segments:
            if isinstance(t, _TS):
                models.append(t)
            else:
                models.append(_TS(**(t.model_dump()
                                     if hasattr(t, "model_dump") else dict(t))))
        return enforce_readability(
            models,
            max_cps=float(getattr(settings, "SUBTITLE_MAX_CPS", 20.0)),
            max_chars_per_line=int(getattr(settings, "SUBTITLE_MAX_CHARS_PER_LINE", 42)),
            min_duration_ms=int(getattr(settings, "SUBTITLE_MIN_DURATION_MS", 833)),
            max_duration_ms=int(getattr(settings, "SUBTITLE_MAX_DURATION_MS", 9000)),
            smart_line_breaks=bool(getattr(settings, "SUBTITLE_SMART_LINE_BREAKS", True)),
            allow_split=True,
        )
    except Exception as _rr_err:
        logger.warning("Post-translation readability re-check skipped (%s)", _rr_err)
        return segments


async def translate_subtitles(segments, source_lang, target_lang, *, video_path=None,
                              glossary=None, orchestrator=None, status_callback=None,
                              job_id=None, whisper_timeout=None, nmt_timeout=None):
    """Translate subtitle segments — the shared translation entry point.

    Tries the editorial LLM first when one is configured and
    ``TRANSLATION_PREFER_LLM`` is set (the default): it translates the source
    text-to-text, 1:1 (every segment keeps its timing + speaker), rendering
    every cue so it never leaves the source language behind. Then, for
    non-English → English, Whisper's native audio→English pass (when
    ``video_path`` is available); otherwise — or when an engine yields nothing /
    still-source-language output — the offline NMT engines (Opus-MT / NLLB). Set
    ``TRANSLATION_PREFER_LLM=False`` for a genuinely offline-only run
    (Whisper-native / NMT only). Returns ``(segments, engine)`` with ``engine``
    in ``{"llm", "whisper", "nmt"}``. Raises ``TranslationFailedError`` (from the
    NMT layer) when the offline fallback can't complete.

    Single source of truth shared by the pipeline and the manual re-translate
    endpoint so they can't drift. When ``job_id`` is given, Whisper VRAM is
    released after a Whisper pass and before a local-NMT load (the low-VRAM
    ordering the 4 GB-GPU pipeline needs).

    EVERY path (LLM / Whisper-native / NMT) runs the per-cue
    ``_llm_cleanup_untranslated`` QA before returning, so no engine can ship a
    track with source-language stragglers (the cleanup previously ran only on
    the NMT path, which let the LLM/Whisper paths leak source-language cues).
    """
    from backend.services.translator import (
        translate_segments_with_fallback, _resolve_translation_engine,
    )

    src = (source_lang or "").lower()
    tgt = (target_lang or "").lower()

    # ── PRIMARY: editorial-LLM translation of the SOURCE transcript ──────────
    # Translate the source text-to-text, 1:1 (every segment keeps its timing +
    # speaker). When a capable LLM is configured — the same orchestrator that
    # already writes the summary / SEO / polish — this is the reliable, COMPLETE
    # path: it translates dialogue, lyrics AND narration and never leaves the
    # source language behind. Whisper's translate task does the opposite (it
    # silently transcribes hard/music segments in the source), which is what
    # produced the half-Japanese "translated" track. Falls through to Whisper-
    # native / offline NMT when no LLM is available or it returns still
    # source-language. ``TRANSLATION_PREFER_LLM`` (default on) gates it.
    #
    # Quality mode (Task 5) routes translation through the offline NMT router's
    # CPU quality path instead, so skip this orchestrator-LLM preemption (and
    # the Whisper-native one below) when it is active.
    from backend.services.translator import translation_quality_mode_active
    _quality_mode = translation_quality_mode_active()
    if _quality_mode:
        logger.info("Translation quality mode active — skipping the LLM-first / "
                    "Whisper-native paths; using the offline CPU quality path")
    if (orchestrator is not None
            and not _quality_mode
            and getattr(settings, "TRANSLATION_PREFER_LLM", True)
            and segments and tgt and tgt != src):
        try:
            from backend.services.translator import (
                translate_via_llm, fraction_untranslated,
            )
            if job_id:
                # The LLM runs via API/Ollama — free the reframer's Whisper VRAM now.
                await _release_whisper_vram(job_id)
            # Route translation through the dedicated translation model
            # (OLLAMA_TRANSLATION_MODEL / OPENROUTER_TRANSLATION_MODEL, e.g.
            # qwen3:4b-instruct-2507) when it differs from the editorial model,
            # so translation gets the higher-quality model while editorial/SEO
            # keep the fast default. None when unset or same as editorial.
            _xlate_model = _resolve_translation_model_override(orchestrator)
            if status_callback:
                try:
                    _msg = ("Translating subtitles with %s…" % _xlate_model
                            if _xlate_model else
                            "Translating subtitles with the editorial model…")
                    await status_callback(_msg)
                except Exception:
                    pass
            _llm = await asyncio.wait_for(
                translate_via_llm(segments, source_lang, target_lang, orchestrator,
                                  glossary=glossary, job_id=job_id or "",
                                  status_callback=status_callback,
                                  model_override=_xlate_model),
                timeout=(nmt_timeout or 1800),
            )
            if _llm:
                _resid = fraction_untranslated(_llm, target_lang)
                if _resid < 0.20:
                    # Universal QA: the LLM can still echo/leave a few hard cues in
                    # the source language. Re-translate those per-cue so the LLM
                    # path can't ship half-source either (this cleanup previously
                    # ran ONLY on the NMT path, so LLM/Whisper leftovers slipped
                    # through). Fail-soft + bounded; a clean draft is a no-op.
                    _llm = await _llm_cleanup_untranslated(
                        _llm, source_lang, target_lang, orchestrator, glossary, job_id)
                    logger.info("Translate via editorial LLM: %d segments → %s (complete)",
                                len(_llm), target_lang)
                    return _llm, "llm"
                logger.warning("LLM translation left %.0f%% in the source language "
                               "— trying other engines.", 100 * _resid)
        except Exception as _le:
            logger.warning("LLM translation unavailable (%s) — falling back", _le)

    _want_whisper = (
        bool(video_path)
        and not _quality_mode
        and getattr(settings, "WHISPER_TRANSLATE_TO_EN", True)
        and tgt == "en" and src not in ("en", "english")
    )
    # Whisper-native is a SECOND full ASR pass — only worth it when it can run on
    # the GPU. On a low-VRAM card (e.g. 4 GB, where VRAM is freed for the next
    # stages) it falls back to CPU and takes ~30 min for a 25-min video, then
    # times out; meanwhile offline NMT (NLLB int8) loads in the freed VRAM and
    # finishes in well under a minute. So gate on free GPU memory and otherwise
    # go straight to NMT — never eat the CPU path.
    _WHISPER_MIN_FREE_GB = float(getattr(settings, "WHISPER_TRANSLATE_MIN_FREE_GB", 4.0))
    _free_gb = _gpu_free_vram_gb() if _want_whisper else 0.0
    # Reuse: when the transcription Whisper model is STILL loaded (the analyze
    # stage deferred its VRAM release for exactly this), the translate pass
    # reuses it with NO second load — so the reload gate doesn't apply. This is
    # what makes Whisper-native →English usable on small (4 GB) cards. The
    # per-pass pre-flight in whisper_translate still picks GPU vs CPU from the
    # free VRAM at that moment, and an OOM there falls back cleanly.
    _engine_cached = _whisper_engine_cached() if _want_whisper else False
    use_whisper = _want_whisper and (_engine_cached or _free_gb >= _WHISPER_MIN_FREE_GB)
    if _want_whisper and not use_whisper:
        logger.info(
            "Whisper-native translate skipped (%.1f GB GPU free < %.1f GB to reload "
            "on GPU, and no cached engine to reuse) — using offline NMT instead.",
            _free_gb, _WHISPER_MIN_FREE_GB,
        )
    elif _want_whisper and _engine_cached and _free_gb < _WHISPER_MIN_FREE_GB:
        logger.info(
            "Whisper-native translate: REUSING the already-loaded model "
            "(%.1f GB free, no second load).", _free_gb)
    if use_whisper:
        if status_callback:
            try:
                await status_callback("Translating audio directly to English (Whisper, offline)…")
            except Exception:
                pass
        try:
            _wt = await asyncio.wait_for(
                asyncio.to_thread(_whisper_native_translate_segments,
                                  video_path, source_lang, glossary, segments),
                timeout=(whisper_timeout or 1800),
            )
        except Exception as _e:
            _wt = None
            logger.warning("Whisper native translate failed (%s) — falling back to offline NMT", _e)
        if _wt:
            # Coverage guard: Whisper's TRANSLATE task skips/merges non-speech
            # (especially singing), so on music/lyric-heavy videos it can emit far
            # less timeline coverage than the source transcription captured —
            # leaving long untranslated gaps that read as "still Japanese". When
            # Whisper-native covers materially less of the audio than the source,
            # discard its sparse output and use dense offline NMT on the full
            # source so every source cue gets a translation.
            _src_cov = _timeline_coverage_s(segments)
            _wt_cov = _timeline_coverage_s(_wt)
            _min_ratio = float(getattr(settings, "WHISPER_TRANSLATE_MIN_COVERAGE", 0.6))
            if _src_cov > 0 and _wt_cov < _min_ratio * _src_cov:
                logger.warning(
                    "Whisper-native translate covered only %.0fs of %.0fs source "
                    "speech (%.0f%% < %.0f%% floor) — discarding sparse output and "
                    "using offline NMT on the full source for complete subtitles.",
                    _wt_cov, _src_cov,
                    (100.0 * _wt_cov / _src_cov) if _src_cov else 0.0,
                    100.0 * _min_ratio,
                )
                _wt = None
        if _wt:
            # Language-purity gate: Whisper's translate task leaves music /
            # narration / hard segments in the SOURCE language on mixed content
            # (a half-Japanese "translated" track). Reject that and use offline
            # NMT on the full source, which translates every cue.
            from backend.services.translator import fraction_untranslated
            _resid = fraction_untranslated(_wt, target_lang)
            if _resid >= 0.20:
                logger.warning(
                    "Whisper-native translate left %.0f%% of cues in the source "
                    "language (mixed output) — using offline NMT instead.",
                    100 * _resid)
                _wt = None
        if _wt:
            if job_id:
                await _release_whisper_vram(job_id)
            # Universal QA: Whisper's translate task leaves the odd hard/music cue
            # in the source language even after the purity gate above (which only
            # rejects a WHOLESALE half-source draft). Re-translate the stragglers
            # per-cue so this path can't ship source either. Fail-soft.
            _wt = await _llm_cleanup_untranslated(
                _wt, source_lang, target_lang, orchestrator, glossary, job_id)
            return _wt, "whisper"

    # Offline NMT path. Free Whisper VRAM first when a local NMT engine will load
    # (so it doesn't stack on top of the reframer's Whisper on a 4 GB card).
    if job_id:
        try:
            if _resolve_translation_engine(src or "auto", tgt) in ("nllb", "opus-mt"):
                await _release_whisper_vram(job_id)
                _vram_snapshot("pre_offline_nmt", job_id)
        except Exception:
            pass
    _nmt_coro = translate_segments_with_fallback(
        segments,
        source_language=source_lang or "auto",
        target_language=target_lang,
        orchestrator=orchestrator,
        glossary=glossary,
        status_callback=status_callback,
    )
    out = (await asyncio.wait_for(_nmt_coro, timeout=nmt_timeout)
           if nmt_timeout else await _nmt_coro)
    # Belt-and-suspenders completeness: the offline NMT (especially FuguMT on
    # colloquial, un-punctuated run-on speech) can leave a chunk of cues in the
    # source language. The offline router is LLM-free by design, but THIS entry
    # point is allowed to use the editorial LLM — so when one is available, clean
    # up only the still-source cues with it instead of shipping half-source subs.
    # Fail-soft + bounded (leftover cues only).
    out = await _llm_cleanup_untranslated(
        out, source_lang, target_lang, orchestrator, glossary, job_id)
    return out, "nmt"


def _validate_translation(raw, source_lang, src_text=None):
    """Strip + verify a candidate translation; '' when unusable (empty, a
    preamble echo, still in the source language, or the model talking ABOUT
    the line instead of translating it — a run shipped a 12-cue refusal
    paragraph as subtitles because only empty/source-echo was checked)."""
    from backend.services.translator import (
        _is_untranslated, looks_like_meta_response)
    v = (raw or "").strip().strip('"').strip()
    try:
        from backend.services.translator import strip_llm_preamble
        v = strip_llm_preamble(v)
    except Exception:
        pass
    if not v or _is_untranslated(v, source_lang):
        return ""
    if looks_like_meta_response(v, src_text):
        return ""
    return v


def _parse_batch_translation_response(raw: str, n: int) -> list:
    """Parse a batched-translation reply into an ``n``-length list (``None`` for
    any line the model didn't return). Accepts a JSON object keyed by 1-based
    index (``{"1": "...", "2": "..."}``) or a JSON array, tolerating code
    fences / preamble. Returns ``[None]*n`` on any parse failure so the caller
    falls back to the per-cue path."""
    out = [None] * n
    if not raw or n <= 0:
        return out
    text = raw.strip()
    # Strip a ```json fence if present.
    if text.startswith("```"):
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    # Find the outermost JSON object/array.
    import json as _json
    for opener, closer in (("{", "}"), ("[", "]")):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            try:
                data = _json.loads(text[a:b + 1])
            except Exception:
                continue
            if isinstance(data, dict):
                for k in range(1, n + 1):
                    v = data.get(str(k), data.get(k))
                    if isinstance(v, str) and v.strip():
                        out[k - 1] = v.strip()
                return out
            if isinstance(data, list):
                for i in range(min(n, len(data))):
                    v = data[i]
                    if isinstance(v, str) and v.strip():
                        out[i] = v.strip()
                return out
    return out


async def _batch_prefill_translations(orchestrator, unique_texts, source_lang,
                                      tgt_name, terms_block, job_id, deadline):
    """Translate ``unique_texts`` in a few batched LLM calls and return
    ``{src_text: translation}`` for the ones that came back clean.

    This front-loads the untranslated-cue recovery: instead of one LLM round
    trip per cue (the ~13-min tail on a garbled transcript), a handful of cues
    go out per call. Whatever a batch fails to translate is simply absent from
    the result — the per-cue loop then handles those with its cloud-escalation
    fallback. Fully fail-soft."""
    out: dict[str, str] = {}
    if not unique_texts:
        return out
    batch_size = max(1, int(getattr(settings, "TRANSLATION_LLM_CLEANUP_BATCH_CUES", 30)))
    batches = [unique_texts[_b:_b + batch_size]
               for _b in range(0, len(unique_texts), batch_size)]

    async def _run_batch(batch: list) -> "list[tuple[str, str]]":
        numbered = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(batch))
        prompt = (
            (terms_block or "")
            + f"Translate each numbered subtitle line into natural, fluent {tgt_name}. "
            f"Return ONLY a JSON object mapping each line number (as a string) to its "
            f"{tgt_name} translation, e.g. {{\"1\": \"...\", \"2\": \"...\"}}. "
            f"Translate ALL {len(batch)} lines; do not merge, drop, add, or renumber "
            f"lines, and do not repeat the original.\n\n{numbered}")
        raw = None
        try:
            raw = await orchestrator.text_completion(
                prompt, max_tokens=max(256, 40 * len(batch)),
                timeout=90, job_id=job_id or "", skip_circuit_breaker=True,
                json_mode=True)
        except Exception:
            raw = None
        parsed = _parse_batch_translation_response(raw or "", len(batch))
        pairs = []
        for src, cand in zip(batch, parsed):
            v = _validate_translation(cand, source_lang, src_text=src)
            if v:
                pairs.append((src, v))
        return pairs

    # Batches are independent (each carries its own numbered lines), so run a
    # small WAVE of them concurrently instead of strictly serially — the wave
    # size is the concurrency bound, and the budget deadline is re-checked
    # between waves so an over-budget cleanup still stops promptly. A local
    # Ollama simply queues the wave server-side (never slower than serial);
    # cloud providers cut the stage's wall-clock by the wave width.
    wave = max(1, int(getattr(settings, "TRANSLATION_LLM_CLEANUP_CONCURRENCY", 3)))
    # A paired Companion advertising >wave parallel slots (Turbo profile)
    # widens the wave — the same /v1/health signal the main translation
    # fan-out uses. Local hosts keep the configured width.
    try:
        from backend.services.translator import _translation_batch_concurrency
        wave = max(wave, await _translation_batch_concurrency())
    except Exception:
        pass
    for _w in range(0, len(batches), wave):
        if deadline is not None and _time.monotonic() > deadline:
            logger.info("[%s] Batched cleanup budget reached (%d done)", job_id, len(out))
            break
        results = await asyncio.gather(
            *(_run_batch(b) for b in batches[_w:_w + wave]),
            return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                continue
            for src, v in res:
                out[src] = v
    return out


async def _llm_cleanup_untranslated(segments, source_lang, target_lang,
                                    orchestrator, glossary, job_id):
    """Re-translate cues the offline NMT left in the source language, ONE CUE AT
    A TIME via a PLAIN-TEXT LLM call.

    FuguMT/NLLB reliably leave long colloquial run-on cues untranslated, and the
    JSON-array LLM path is brittle with small local models — qwen2.5:3b returned
    unparseable batched output and bailed, so the subtitles shipped ~25%
    Japanese. A per-cue plain-text request ("translate this line; reply with only
    the translation") is the most robust local-model call: no JSON to misparse
    and no cross-cue alignment risk, so it recovers the leftovers FuguMT
    couldn't. Bounded (cue cap + wall-clock budget) and fully fail-soft — any
    failure keeps the existing (source) cue. Returns ``segments`` unchanged when
    there's nothing to fix / no orchestrator / a CJK target."""
    if not orchestrator or not segments:
        return segments
    try:
        from backend.services.translator import (
            _cjk_ratio, _CJK_LANGS, fraction_untranslated, _is_untranslated,
        )
        from backend.models import TranscriptSegment
    except Exception:
        return segments
    _tgt = (target_lang or "").strip().lower().split("-")[0]
    if _tgt in _CJK_LANGS:
        return segments  # a CJK target legitimately contains CJK

    def _txt(s):
        return (s.get("text", "") if isinstance(s, dict) else getattr(s, "text", "")) or ""

    try:
        # _is_untranslated covers BOTH CJK script and (for Japanese sources)
        # transliterated ROMAJI — the old _cjk_ratio-only filter never even
        # selected romaji cues ("Nametotte ageru kara.") for cleanup, so they
        # shipped in the English track.
        # Also re-translate structural word-salad cues (a "·"/"•"/"|"-joined
        # single-word list — a small model echoing the glossary template). This
        # is a zero-false-positive structural check, so it's safe to add to the
        # universal recovery net across every translation path.
        try:
            from backend.services.translator import (
                _word_salad_reason as _wsr,
                _cjk_remnant_reason as _cjkr,
            )
        except Exception:
            _wsr = lambda _t: None
            _cjkr = lambda _t: None
        # _is_untranslated owns fully-CJK / romaji cues (cjk_ratio > 0.30);
        # _wsr owns the "·"-joined glossary-echo salad. But a Latin-DOMINANT
        # cue with a few stranded CJK glyphs ("From Nagランチポイント AX, we're
        # confirming…") slips past both — cjk_ratio is only ~0.13, so it
        # shipped raw katakana in the English track every run. _cjkr is the
        # net built for exactly this (≥3 Latin AND CJK ≤ Latin), and it's
        # zero-false-positive on real English (it requires actual CJK chars).
        leftover_idx = [i for i, s in enumerate(segments)
                        if _is_untranslated(_txt(s), source_lang)
                        or (getattr(settings, "TRANSLATION_GARBLE_DETECT_ENABLED", True)
                            and (_wsr(_txt(s)) or _cjkr(_txt(s))))]
        if not leftover_idx:
            return segments

        _cap = int(getattr(settings, "TRANSLATION_LLM_CLEANUP_MAX_CUES", 500) or 0)
        _budget = float(getattr(settings, "TRANSLATION_LLM_CLEANUP_BUDGET_S", 1200) or 0)
        if _cap <= 0:
            return segments  # cleanup disabled
        if len(leftover_idx) > _cap:
            logger.warning(
                "[%s] %d untranslated cue(s) exceed the LLM-cleanup cap (%d) — "
                "skipping; transcript may be too garbled to recover cue-by-cue",
                job_id, len(leftover_idx), _cap)
            return segments

        _tgt_name = "English" if _tgt == "en" else (target_lang or "English")
        # Recurring-name glossary so each cue's re-translation renders names the
        # SAME way the main pass did (consistency — no "Mika"/"Mikka"/"Mikako"
        # drift, no coined name turned into an ordinary word). Same auto-extractor
        # translate_via_llm uses; empty string when nothing recurs.
        _terms_block = ""
        try:
            from backend.services.glossary import build_translation_glossary_block
            _terms_block = build_translation_glossary_block(
                segments, source_lang, _tgt_name)
        except Exception:
            _terms_block = ""
        logger.info(
            "[%s] Offline NMT left %d/%d cue(s) in the source language (%.0f%%) — "
            "per-cue LLM cleanup (budget %.0fs)",
            job_id, len(leftover_idx), len(segments),
            100 * fraction_untranslated(segments, target_lang), _budget)
        # Accurate, visible status so the (multi-minute) cleanup doesn't look idle.
        try:
            await _update_progress(
                job_id, JobStatus.TRANSLATING, 68,
                f"Recovering {len(leftover_idx)} untranslated subtitle(s) with the LLM…",
                heartbeat_label="subtitle translation")
        except Exception:
            pass

        _t0 = _time.monotonic()
        _deadline = (_t0 + _budget) if _budget > 0 else None
        _fixed = 0
        # The same hallucinated/looped run-on repeats across many cues — translate
        # each UNIQUE source text once and reuse it, so the cleanup is fast and
        # consistent. "" caches an attempted-but-failed text so its duplicates
        # are skipped instead of re-tried.
        _cache: dict[str, str] = {}
        # Batched pre-pass: translate the unique leftovers a few per call so the
        # per-cue loop below fast-paths them from _cache instead of paying one
        # LLM round trip each (the multi-minute recovery tail). Anything the
        # batch can't translate stays absent → the per-cue path (with cloud
        # escalation) still handles it. Gated + fail-soft.
        if getattr(settings, "TRANSLATION_LLM_CLEANUP_BATCH", True):
            try:
                _uniq, _seen = [], set()
                for _i in leftover_idx:
                    _st = _txt(segments[_i]).strip()
                    if _st and _st not in _seen:
                        _seen.add(_st)
                        _uniq.append(_st)
                if len(_uniq) > 1:
                    _pre = await _batch_prefill_translations(
                        orchestrator, _uniq, source_lang, _tgt_name,
                        _terms_block, job_id, _deadline)
                    _cache.update(_pre)
                    logger.info(
                        "[%s] Batched cleanup pre-translated %d/%d unique cue(s)",
                        job_id, len(_pre), len(_uniq))
            except Exception as _batch_err:
                logger.info("[%s] Batched cleanup pre-pass skipped: %s", job_id, _batch_err)
        # Translate the remaining unique leftovers CONCURRENTLY (the Companion
        # serves num_parallel slots — the old strictly-serial loop paid one
        # full round trip per cue and was a visible multi-minute tail).
        # Results land in _cache; the apply loop below then never awaits.
        _todo = []
        _seen_todo = set()
        for i in leftover_idx:
            _st = _txt(segments[i]).strip()
            if _st and _st not in _cache and _st not in _seen_todo:
                _seen_todo.add(_st)
                _todo.append(_st)

        async def _recover_one(src_text: str) -> None:
            if _budget > 0 and _time.monotonic() - _t0 > _budget:
                return  # budget reached — leave uncached (draft kept)
            prompt = (
                (_terms_block or "")
                + f"Translate this subtitle line into natural, fluent {_tgt_name}. "
                f"Reply with ONLY the {_tgt_name} translation — no quotes, no "
                f"notes, do not repeat the original.\n\n{src_text}")
            # ``except Exception`` only — a real cancel (CancelledError, a
            # BaseException) still propagates and stops the run.
            resp = None
            try:
                resp = await orchestrator.text_completion(
                    prompt, timeout=60, job_id=job_id or "", skip_circuit_breaker=True)
            except Exception:
                resp = None
            t = _validate_translation(resp, source_lang, src_text=src_text)
            if not t:
                # Local chain dead OR it echoed the source back (the 21:32
                # run: 6/17 flagged cues shipped because qwen2.5:3b echoed
                # romaji and the cloud net only caught EXCEPTIONS, not
                # echoes). Any unusable local answer escalates to the
                # cloud polish model — these are a handful of cues.
                try:
                    from backend.services.transcript_polisher import (
                        _cloud_polish_completion)
                    t = _validate_translation(
                        await _cloud_polish_completion(prompt, 60), source_lang,
                        src_text=src_text)
                except Exception:
                    t = ""
            _cache[src_text] = t or ""

        if _todo:
            _rec_conc = max(1, int(getattr(
                settings, "TRANSLATION_LLM_CLEANUP_CONCURRENCY", 3)))
            # Widen to the Companion's advertised num_parallel when higher
            # (same signal as the main translation fan-out); local hosts
            # keep the configured width.
            try:
                from backend.services.translator import (
                    _translation_batch_concurrency)
                _rec_conc = max(_rec_conc, await _translation_batch_concurrency())
            except Exception:
                pass
            _rec_sem = asyncio.Semaphore(_rec_conc)

            async def _guarded_recover(s: str) -> None:
                async with _rec_sem:
                    await _recover_one(s)

            await asyncio.gather(*(_guarded_recover(s) for s in _todo),
                                 return_exceptions=False)
            if _budget > 0 and _time.monotonic() - _t0 > _budget:
                logger.warning("[%s] LLM cleanup budget reached (%d unique done)",
                               job_id, len(_cache))

        for i in leftover_idx:
            cur = segments[i]
            src_text = _txt(cur).strip()
            if not src_text:
                continue
            t = _cache.get(src_text)
            if not t:  # failed / budget-skipped — the draft cue stands
                continue
            # Same deterministic output failsafes the main translate path
            # applies — this per-cue recovery bypassed them, and its raw
            # answers shipped invented "MECA:"/"MIKA:" speaker labels.
            try:
                from backend.services.translator import (
                    clamp_runaway_translation as _rc_clamp,
                    strip_invented_speaker_labels as _rc_strip,
                )
                t = _rc_clamp(_rc_strip(t, src_text), src_text)
            except Exception:
                pass
            if glossary:
                for k, v in glossary.items():
                    ks, vs = (k or "").strip(), (v or "").strip()
                    if ks and vs and ks in t:
                        t = t.replace(ks, vs)
            if isinstance(cur, dict):
                segments[i] = {**cur, "text": t}
            else:
                segments[i] = TranscriptSegment(
                    text=t,
                    start=float(getattr(cur, "start", 0.0) or 0.0),
                    end=float(getattr(cur, "end", 0.0) or 0.0),
                    speaker=getattr(cur, "speaker", None) or "Speaker 1")
            _fixed += 1
        logger.info(
            "[%s] LLM cleanup recovered %d/%d cue(s); %.0f%% source-script remaining",
            job_id, _fixed, len(leftover_idx),
            100 * fraction_untranslated(segments, target_lang))

        # ── Verified purity: anything STILL flagged is a visible defect, not
        # a silent one. Re-scan the touched cues; survivors get logged with
        # their timestamps into the job warnings so the user sees exactly
        # which lines shipped impure instead of discovering them in the SRT.
        try:
            _still = [
                i for i in leftover_idx
                if _is_untranslated(_txt(segments[i]), source_lang)
            ]
            if _still:
                def _fmt(i):
                    s = segments[i]
                    st = float((s.get("start") if isinstance(s, dict)
                                else getattr(s, "start", 0)) or 0)
                    return f"[{int(st // 60)}:{int(st % 60):02d}] {_txt(s)[:40]}"
                _listing = "; ".join(_fmt(i) for i in _still[:8])
                if len(_still) > 8:
                    _listing += f"; +{len(_still) - 8} more"
                _record_pipeline_warning(
                    job_id,
                    f"{len(_still)} subtitle cue(s) could not be fully converted "
                    f"to the target language: {_listing}")
                logger.warning(
                    "[%s] Purity check: %d cue(s) still source-language after "
                    "recovery: %s", job_id, len(_still), _listing)
        except Exception:
            pass
        return segments
    except Exception as _e:  # noqa: BLE001 — cleanup is best-effort
        logger.info("[%s] LLM leftover cleanup skipped (%s)", job_id, _e)
        return segments


# Back-compat alias — historical name. This path is LLM-first now, not
# offline-only.
translate_offline = translate_subtitles


def release_torch_gpu_memory():
    """Release all torch GPU memory. Safe to call multiple times, even if torch not loaded."""
    try:
        import gc
        import torch
        if not torch.cuda.is_available():
            return
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        # Try allocator reset for stubborn cached memory
        try:
            if hasattr(torch.cuda, 'memory') and hasattr(torch.cuda.memory, '_set_allocator_settings'):
                torch.cuda.memory._set_allocator_settings("")
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass
        reserved = torch.cuda.memory_reserved() / 1024 / 1024
        logger.info("Torch GPU memory released: %.0fMB still reserved", reserved)
    except ImportError:
        pass
    except Exception as e:
        logger.debug("Torch GPU release error: %s", e)


async def _trigger_ollama_gpu_rediscovery(job_id: str, provider):
    """After releasing torch VRAM, force Ollama to re-discover GPU.

    Ollama caches GPU state from startup. If discovery failed (timeout) or
    the GPU was full (torch hogging VRAM), all subsequent loads use CPU.
    Loading a model with num_gpu=99 AND a vision request triggers a fresh
    GPU scan for both the LLM and the CLIP vision encoder.
    """
    if not hasattr(provider, '_host'):
        return False
    try:
        host = provider._host
        vision_model = provider._primary_model
        logger.info("[%s] Triggering Ollama GPU re-discovery after VRAM release...", job_id)

        # First clear any CPU-loaded models
        if hasattr(provider, 'clear_vram'):
            await provider.clear_vram()
        await asyncio.sleep(2)

        # Generate a tiny 1x1 test image for vision probe
        import base64 as _b64
        _tiny_img = _b64.b64encode(
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
            b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
            b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
            b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
        ).decode()

        # Load vision model with GPU forced AND an image to trigger CLIP GPU allocation
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{host}/api/chat",
                json={
                    "model": vision_model,
                    "messages": [{"role": "user", "content": "test", "images": [_tiny_img]}],
                    "stream": False,
                    "options": {"num_gpu": 99, "num_predict": 1},
                },
                timeout=120,
            )
            if resp.status_code == 200:
                ps = await client.get(f"{host}/api/ps", timeout=10)
                if ps.status_code == 200:
                    for m in ps.json().get("models", []):
                        if m.get("size_vram", 0) > 0:
                            logger.info(
                                "[%s] Ollama GPU re-discovery succeeded — %s on GPU (%.0fMB VRAM)",
                                job_id, m.get("name", ""), m.get("size_vram", 0) / 1024 / 1024,
                            )
                            # Don't clear — leave model loaded so scene analysis uses GPU
                            if hasattr(provider, '_force_cpu'):
                                provider._force_cpu = False
                            return True
                logger.warning("[%s] Ollama GPU re-discovery: model still on CPU", job_id)
                # Unload CPU model so scene analysis can retry on GPU
                if hasattr(provider, 'clear_vram'):
                    await provider.clear_vram()
                return False
            elif resp.status_code == 500:
                # OOM during GPU load — model won't fit. Let scene analysis handle CPU fallback
                logger.warning("[%s] Ollama GPU re-discovery: vision model OOM on GPU (HTTP 500)", job_id)
                if hasattr(provider, 'clear_vram'):
                    await provider.clear_vram()
                return False
            else:
                logger.warning("[%s] Ollama GPU re-discovery failed: HTTP %d", job_id, resp.status_code)
                return False
    except Exception as e:
        logger.warning("[%s] Ollama GPU re-discovery error: %s", job_id, e)
        return False


# Dedicated thread pool for base64 frame encoding so it never competes
# with the default executor or the Whisper transcription pool.
_b64_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="b64enc")

# ── Pipeline stage timeouts ──────────────────────────────────────────
_METADATA_TIMEOUT = 120            # 2 min for FFprobe metadata
_EXTRACTION_TIMEOUT = 600          # 10 min for frame + audio extraction
_SUMMARY_CLIP_TIMEOUT = 900        # 15 min for summary + clip detection
_B64_ENCODE_TIMEOUT = 300          # 5 min for base64 frame encoding


# Pure-Python helpers live in pipeline_helpers so unit tests can import
# them without pulling in the full LLM provider stack. Re-export the
# public names so existing pipeline.py call sites keep working.
from backend.services.pipeline_helpers import (  # noqa: E402
    _hash_file_sha256,
    _maybe_use_cached_extraction,
    _write_extraction_manifest,
    _stage_timer,
    _record_pipeline_warning,
    _drain_pipeline_telemetry,
    is_synthetic_scene,
    resolve_sample_fps,
    resolve_clip_progress,
    translation_progress_pct,
)
from backend.services import pipeline_checkpoint  # noqa: E402
from backend.services import stage_checkpoints  # noqa: E402

# ── Background source-hash tasks (one per running job) ──────────────
# The SHA-256 of the source used to be computed ON the critical path (a full
# sequential read — 10-60 s for multi-GB files on array storage) after a fresh
# extraction, and AGAIN inside the re-analyze cache probe. The pipeline now
# starts one background hash task right after metadata extraction (it reads
# the same file ffmpeg is about to read, so the page cache absorbs most of the
# cost) and every consumer awaits that single task. Registered per job so
# ``run_analysis``'s cleanup can cancel a straggler on failure/cancellation.
_bg_hash_tasks: dict[str, asyncio.Task] = {}


def _start_source_hash_task(job_id: str, video_path: str) -> "asyncio.Task | None":
    """Kick off the background SHA-256 of ``video_path``. Fail-soft: returns
    ``None`` on any error and the callers fall back to hashing inline."""
    try:
        task = asyncio.create_task(asyncio.to_thread(_hash_file_sha256, video_path))

        def _swallow(t: asyncio.Task):
            # Retrieve the result so a cancelled/failed straggler never logs
            # "exception was never retrieved".
            try:
                t.exception()
            except (asyncio.CancelledError, Exception):
                pass

        task.add_done_callback(_swallow)
        _bg_hash_tasks[job_id] = task
        return task
    except Exception as _hash_start_err:
        logger.info("[%s] background source hash not started (%s); "
                    "falling back to inline hashing", job_id, _hash_start_err)
        return None


async def _await_source_hash(job_id: str, task, video_path: str) -> str:
    """Await the background hash (or hash inline when it's absent/failed).
    Returns "" when the file can't be read — same contract as
    ``_hash_file_sha256``."""
    if task is not None:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise  # WE were cancelled — propagate; the task keeps its result
            logger.info("[%s] background source hash was cancelled; rehashing inline",
                        job_id)
        except Exception as _hash_err:
            logger.info("[%s] background source hash failed (%s); rehashing inline",
                        job_id, _hash_err)
    return await asyncio.to_thread(_hash_file_sha256, video_path)


# ── Pipeline heartbeat — prevents >15s gaps in progress updates ──────
# The asyncio task driving each in-flight run_analysis, so the stall
# watchdog can cancel a WEDGED run (a native call that never returns can't
# honor the cooperative cancel event — only cancelling the awaiting task
# frees the pipeline and its semaphore; the wedged thread is abandoned).
_run_tasks: dict = {}
# Jobs whose in-flight cancellation is a stall-REVIVE (requeue + resume
# from checkpoint) or a stall-FAIL (attempts exhausted) rather than a user
# cancel — consumed by run_analysis's CancelledError handler.
_stall_revive_pending: set = set()
_stall_fail_pending: set = set()
# Jobs whose in-flight cancellation is a user ABORT ("Cancel import" — stop
# NOW, don't wait for a cooperative checkpoint). Consumed by the same handler
# so the job lands on CANCELLED instead of propagating as a bare task kill
# that would leave the row stuck on PROCESSING forever.
_user_abort_pending: set = set()

_MAX_STALL_RESUME_ATTEMPTS = max(
    0, int(os.environ.get("CLIPAI_MAX_RESUME_ATTEMPTS", "3") or 3))


def _stall_auto_resume_enabled() -> bool:
    """Same switch as startup auto-resume: CLIPAI_AUTO_RESUME=0 disables."""
    return os.environ.get("CLIPAI_AUTO_RESUME", "1").strip().lower() \
        not in ("0", "false", "no")


async def _handle_stalled_run(job_id: str, stage: str, silent_s: float):
    """A run emitted NO real progress for the stall window: presume a wedged
    native call (hung decoder, GPU deadlock) that the heartbeat is masking.
    Requeue for a checkpoint resume (capped attempts) — or fail loudly — then
    cancel the run task, which releases the pipeline semaphore even though
    the wedged worker thread never returns."""
    task = _run_tasks.get(job_id)
    if task is None or task.done():
        return
    job = await database.load_job(job_id)
    attempts = int(getattr(job, "resume_attempts", 0) or 0) if job else 0
    if _stall_auto_resume_enabled() and attempts < _MAX_STALL_RESUME_ATTEMPTS:
        logger.error(
            "[%s] STALLED: no pipeline progress for %.0f min (stage '%s') — "
            "presumed wedged; cancelling the run and resuming from "
            "checkpoint (attempt %d/%d)",
            job_id, silent_s / 60, stage or "?",
            attempts + 1, _MAX_STALL_RESUME_ATTEMPTS)
        await database.update_job_status(
            job_id, status=JobStatus.QUEUED, progress=0,
            resume_attempts=attempts + 1,
            progress_message=(
                f"Stage '{stage or 'analysis'}' stalled — restarting from "
                f"checkpoint (attempt {attempts + 1}/"
                f"{_MAX_STALL_RESUME_ATTEMPTS})…"))
        _stall_revive_pending.add(job_id)
    else:
        logger.error(
            "[%s] STALLED: no pipeline progress for %.0f min (stage '%s') — "
            "auto-resume %s; marking FAILED",
            job_id, silent_s / 60, stage or "?",
            "disabled" if not _stall_auto_resume_enabled()
            else f"gave up after {attempts} attempt(s)")
        await database.update_job_status(
            job_id, status=JobStatus.FAILED,
            progress_message=(
                f"Stage '{stage or 'analysis'}' stalled (no progress for "
                f"{int(silent_s / 60)} min) — re-analyse to retry."))
        _stall_fail_pending.add(job_id)
    task.cancel()


class _PipelineHeartbeat:
    """Emits keepalive messages when no real progress update has been sent —
    and watches for a run that has stopped making progress entirely."""

    def __init__(self, job_id: str, interval: float = 15.0,
                 persist_interval: float = 60.0,
                 stall_after_s: float | None = None,
                 tick: float = 5.0):
        self.job_id = job_id
        self.interval = interval
        # DB liveness stamps are much sparser than WS keepalives — one tiny
        # write a minute is enough for revive to detect a dead run in
        # minutes, without adding real write load.
        self.persist_interval = persist_interval
        self.last_emit = _time.monotonic()
        self._last_persist = _time.monotonic()
        # Stall watchdog: last REAL progress (touch()), not WS keepalives.
        # The keepalive/heartbeat_at path is exactly what masks a wedged run
        # from the staleness-based revive, so the watchdog must key off
        # touch() alone.
        if stall_after_s is None:
            stall_after_s = max(
                0, int(getattr(settings, "PIPELINE_STALL_MINUTES", 60))) * 60.0
        self.stall_after_s = stall_after_s
        self._last_touch = _time.monotonic()
        self._stall_fired = False
        self._tick = max(0.05, tick)
        self.current_stage = ""
        self.stage_start = _time.monotonic()
        self._task: asyncio.Task | None = None

    def touch(self, stage: str = ""):
        """Call whenever a real progress event is emitted."""
        self.last_emit = _time.monotonic()
        self._last_touch = _time.monotonic()
        if stage and stage != self.current_stage:
            self.current_stage = stage
            self.stage_start = _time.monotonic()

    async def _run(self):
        """Background loop that checks for staleness every 5 seconds."""
        try:
            while True:
                await asyncio.sleep(self._tick)
                # Stall watchdog: a run with no REAL progress for the whole
                # window is wedged — hand it to the revive path. Fired once.
                if (self.stall_after_s > 0 and not self._stall_fired):
                    silent = _time.monotonic() - self._last_touch
                    if silent >= self.stall_after_s:
                        self._stall_fired = True
                        try:
                            await _handle_stalled_run(
                                self.job_id, self.current_stage, silent)
                        except Exception:
                            logger.exception(
                                "[%s] stall handler failed", self.job_id)
                elapsed_since_emit = _time.monotonic() - self.last_emit
                if elapsed_since_emit >= self.interval and self.current_stage:
                    stage_elapsed = int(_time.monotonic() - self.stage_start)
                    mins, secs = divmod(stage_elapsed, 60)
                    msg = f"Still processing... ({self.current_stage} \u2014 {mins}m {secs}s elapsed)"
                    # Only broadcast via WebSocket — don't update DB to avoid
                    # overwriting real progress values with heartbeat messages.
                    await broadcast_ws(self.job_id, {
                        "type": "heartbeat",
                        "message": msg,
                    })
                    self.last_emit = _time.monotonic()
                # Persist liveness (~1/min) so revive can distinguish a long
                # silent stage from a dead run. heartbeat_at is a dedicated
                # field — progress values/messages are never touched, so this
                # can't clobber real progress (the reason the WS keepalive
                # deliberately skipped the DB).
                if _time.monotonic() - self._last_persist >= self.persist_interval:
                    self._last_persist = _time.monotonic()
                    try:
                        from datetime import datetime as _dt, timezone as _tz
                        await database.update_job_status(
                            self.job_id,
                            heartbeat_at=_dt.now(_tz.utc).isoformat(),
                        )
                    except Exception:
                        pass  # liveness is best-effort — never break a run
        except asyncio.CancelledError:
            pass

    def start(self):
        self._task = asyncio.create_task(self._run())

    def stop(self):
        if self._task:
            self._task.cancel()
            self._task = None


# Active heartbeats per job
_heartbeats: dict[str, _PipelineHeartbeat] = {}


def set_heartbeat_stage(job_id: str, stage: str) -> None:
    """Re-label the keepalive for a sub-phase that doesn't emit progress.

    The heartbeat's stage label is normally derived from the job STATUS via
    ``_update_progress``. Phases that run AFTER the clip stage but before the
    COMPLETE save (Auto-SEO, caption refresh) keep the status on
    ``detecting_clips`` and emit no progress, so the 15s keepalive kept saying
    "Still processing... (clip detection — Xm elapsed)" for minutes while it was
    actually generating SEO. Calling this once at the top of such a phase makes
    the keepalive name the real work and reset its elapsed clock."""
    hb = _heartbeats.get(job_id)
    if hb:
        hb.touch(stage)


def is_job_analyzing(job_id: str) -> bool:
    """True while ``run_analysis`` is actively processing this job.

    A heartbeat is registered for the whole run and removed in the ``finally``,
    so this is a cheap in-memory signal. Used by the file-serving endpoint to
    avoid kicking off a CPU-heavy browser-preview transcode that would contend
    with the live offline pipeline (which is what stalled the preview player)."""
    return job_id in _heartbeats


def has_live_run(job_id: str) -> bool:
    """True while THIS process has a ``run_analysis`` task for the job — from
    the moment the run registers its cancel event (BEFORE it waits on the
    concurrency gate) until its ``finally`` cleanup.

    The gate wait is the crucial difference from :func:`is_job_analyzing`:
    a queued run writes no heartbeat while it waits for a slot (the heartbeat
    only starts once the gate admits it), so a job stuck behind a 90-minute
    video looks DEAD to the staleness-based revive after 15 minutes. The
    revive must consult this instead of spawning a second, concurrent run of
    the same job (same job dir, same frames — they'd trample each other)."""
    return job_id in _cancel_events or job_id in _heartbeats


def spawn_analysis(job_id: str, *, resume: bool = False) -> asyncio.Task:
    """Start ``run_analysis`` as a fire-and-forget task the event loop can't
    garbage-collect mid-run — asyncio holds only WEAK references to bare
    ``create_task`` results, so an unreferenced analysis task can vanish
    silently between stages. Every fire-and-forget analysis spawn must come
    through here."""
    task = asyncio.get_running_loop().create_task(
        run_analysis(job_id, resume=resume))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task

# Strong references to in-flight background tasks so the asyncio loop
# doesn't garbage-collect them mid-flight (transcript polish + subtitle
# translation, scheduled after analysis completes).
_background_tasks: set[asyncio.Task] = set()

class AnalysisGate:
    """Semaphore-like concurrency gate whose limit can be resized at runtime.

    A plain ``asyncio.Semaphore`` can't change size once tasks hold permits —
    swapping in a fresh one would let old holders release into the discarded
    object while new acquirers race the replacement, momentarily exceeding the
    limit. This gate counts active holders under one Condition instead, so the
    Settings page can change the limit live: raising it wakes queued jobs
    immediately, lowering it just lets running analyses finish and admits the
    next ones under the new cap. Same ``async with`` interface as a Semaphore.
    """

    def __init__(self, limit: int):
        self._limit = max(1, int(limit))
        self._active = 0
        self._cond = asyncio.Condition()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def active(self) -> int:
        return self._active

    def set_limit(self, n: int) -> None:
        self._limit = max(1, int(n))

        # Waking waiters needs the Condition's lock, which a sync caller (the
        # Settings endpoint handler) doesn't hold — do it in a task. Without
        # a running loop there are no waiters to wake; the new limit still
        # applies on the next acquire/release.
        async def _wake():
            async with self._cond:
                self._cond.notify_all()

        try:
            asyncio.get_running_loop().create_task(_wake())
        except RuntimeError:
            pass

    async def __aenter__(self):
        async with self._cond:
            await self._cond.wait_for(lambda: self._active < self._limit)
            self._active += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        async with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()
        return False


# Gate limiting concurrent analyses (resizable via Settings > Advanced)
_analysis_semaphore: AnalysisGate | None = None

# WebSocket broadcast registry
_ws_subscribers: dict[str, list] = {}

# Cancellation events — set() means "please cancel"
_cancel_events: dict[str, asyncio.Event] = {}


class CancelledError(Exception):
    """Raised when a job is cancelled by the user."""


def request_cancel(job_id: str):
    """Signal a running job to stop at the next checkpoint."""
    ev = _cancel_events.get(job_id)
    if ev:
        ev.set()
        logger.info(f"Cancellation requested for job {job_id}")


def is_cancel_requested(job_id: str) -> bool:
    ev = _cancel_events.get(job_id)
    return ev.is_set() if ev else False


def _check_cancelled(job_id: str):
    """Raise CancelledError if the job has been cancelled."""
    if is_cancel_requested(job_id):
        raise CancelledError(f"Job {job_id} was cancelled by user")


def abort_analysis(job_id: str) -> bool:
    """Stop a running analysis NOW — the "Cancel import" contract.

    ``request_cancel`` alone is COOPERATIVE: the run only notices at the next
    ``_check_cancelled`` checkpoint, so a long stage (a whisper decode, a face
    loop over thousands of frames) keeps burning GPU for minutes after the
    user clicked Cancel. This sets the cooperative flag too — a run sitting
    right at a checkpoint exits cleanly through the normal path — and then
    cancels the task so anything mid-stage stops immediately.

    Returns True when a live run was actually cancelled."""
    task = _run_tasks.get(job_id)
    if task is None or task.done():
        # Nothing running here. Still flag any existing cancel event (the job
        # may be between stages), but don't fabricate one — that would leak an
        # event for a job this process isn't running.
        request_cancel(job_id)
        return False
    # Set the cooperative flag directly: request_cancel is a no-op when the
    # event doesn't exist yet, and a run that reaches a checkpoint on its own
    # should still exit through the clean path.
    ev = _cancel_events.get(job_id)
    if ev is None:
        ev = _cancel_events[job_id] = asyncio.Event()
    ev.set()
    # Tell the CancelledError handler this kill is a user abort, so the job
    # is recorded CANCELLED rather than re-raising (which would leave the row
    # stuck on PROCESSING with no runner behind it). User intent also outranks
    # any in-flight (or lingering) stall verdict: without these discards a
    # stale revive flag would RESURRECT the job the user just cancelled.
    _stall_revive_pending.discard(job_id)
    _stall_fail_pending.discard(job_id)
    _user_abort_pending.add(job_id)
    task.cancel()
    logger.info("[%s] analysis aborted by user (hard cancel)", job_id)
    return True


def get_semaphore() -> AnalysisGate:
    global _analysis_semaphore
    if _analysis_semaphore is None:
        _analysis_semaphore = AnalysisGate(settings.CONCURRENT_ANALYSES)
    return _analysis_semaphore


def apply_concurrency(n: int) -> int:
    """Set how many analyses may run at once (Settings > Advanced), live.

    Takes effect without a restart: raising the limit admits queued jobs
    immediately; lowering it never interrupts running analyses — they finish,
    and the queue drains under the new cap. Returns the effective limit."""
    n = max(1, min(8, int(n)))
    settings.CONCURRENT_ANALYSES = n
    if _analysis_semaphore is not None:
        _analysis_semaphore.set_limit(n)
    logger.info("Concurrent analyses limit set to %d", n)
    return n


def active_analyses() -> int:
    """How many analyses hold a slot right now (0 if none started yet)."""
    return _analysis_semaphore.active if _analysis_semaphore else 0


def register_ws_subscriber(job_id: str, ws):
    if job_id not in _ws_subscribers:
        _ws_subscribers[job_id] = []
    _ws_subscribers[job_id].append(ws)


def unregister_ws_subscriber(job_id: str, ws):
    if job_id in _ws_subscribers:
        _ws_subscribers[job_id] = [w for w in _ws_subscribers[job_id] if w is not ws]
        if not _ws_subscribers[job_id]:
            del _ws_subscribers[job_id]


async def broadcast_ws(job_id: str, message: dict):
    """Broadcast a message to all WebSocket subscribers for a job."""
    from enum import Enum
    # Pre-sanitize: ensure all values are JSON-safe primitives (no Enum remnants)
    safe_message = {}
    for k, v in message.items():
        if isinstance(v, Enum):
            safe_message[k] = str(v.value) if hasattr(v, 'value') else str(v)
        else:
            safe_message[k] = v
    # Persist the event to the job's durable log BEFORE broadcasting, so the
    # PROCESSING LOG survives tab reloads / new devices / container restarts and
    # is captured even when no client is currently subscribed. Best-effort,
    # synchronous (no await → atomic), and filtered/throttled internally.
    try:
        from backend.services.job_events import append_job_event
        append_job_event(job_id, safe_message)
    except Exception:
        pass
    subscribers = _ws_subscribers.get(job_id, [])
    dead = []
    for ws in subscribers:
        try:
            await ws.send_json(safe_message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        unregister_ws_subscriber(job_id, ws)


PIPELINE_STAGES = [
    {"id": "queue",          "label": "Queue",               "status": "queued",             "start_pct": 0,   "end_pct": 1},
    {"id": "metadata",       "label": "Video Metadata",       "status": "extracting_frames",  "start_pct": 2,   "end_pct": 5},
    {"id": "extraction",     "label": "Frame & Audio",        "status": "extracting_frames",  "start_pct": 5,   "end_pct": 14},
    {"id": "face_detection", "label": "Face Detection",       "status": "analyzing_scenes",   "start_pct": 15,  "end_pct": 42},
    {"id": "transcription",  "label": "Audio Transcription",  "status": "analyzing_scenes",   "start_pct": 42,  "end_pct": 56},
    {"id": "diarization",    "label": "Speaker Detection",    "status": "analyzing_scenes",   "start_pct": 56,  "end_pct": 58},
    {"id": "conversion",     "label": "Scene Conversion",     "status": "analyzing_scenes",   "start_pct": 60,  "end_pct": 62},
    # Bands below match what the live code actually emits (translation ticks
    # 63-69% via translation_progress_pct, the summary stage announces at 70)
    # — the old sequential 62-76/76-80 declaration mislabeled every live
    # translation event as "Video Summary" in the processing log.
    {"id": "translation",    "label": "Subtitle Translation", "status": "translating",        "start_pct": 63,  "end_pct": 69},
    {"id": "summary",        "label": "Video Summary",        "status": "generating_summary", "start_pct": 70,  "end_pct": 79},
    {"id": "clips",          "label": "Clip Detection",       "status": "detecting_clips",    "start_pct": 80,  "end_pct": 98},
    {"id": "saving",         "label": "Saving Results",       "status": "detecting_clips",    "start_pct": 98,  "end_pct": 100},
    # Post-COMPLETE enrichment lane (deferred SEO) — narrated via lane events.
    {"id": "seo",            "label": "SEO Enrichment",       "status": "complete",           "start_pct": 100, "end_pct": 100},
]


def _resolve_pipeline_stage(status: str, progress: int) -> dict:
    """Return the best-matching PIPELINE_STAGES entry for the given status+progress."""
    best = None
    for stage in PIPELINE_STAGES:
        if stage["status"] == status and stage["start_pct"] <= progress <= stage["end_pct"]:
            best = stage
    if best is None:
        # Fallback: match on status alone, pick the stage whose range includes progress
        # or the closest one
        candidates = [s for s in PIPELINE_STAGES if s["status"] == status]
        if candidates:
            best = min(candidates, key=lambda s: abs((s["start_pct"] + s["end_pct"]) / 2 - progress))
    return best or {}


# Jobs currently in the COMPLETE-finalization window. While a job is here,
# every in-flight / queued progress relay is a no-op so it can NEVER write a
# non-terminal status (e.g. ``detecting_clips``) over the COMPLETE save. This
# is stronger than ``protect_terminal`` (which can be defeated by a relay that
# loaded the pre-COMPLETE snapshot and commits just after the COMPLETE write):
# the gate is a synchronous set-membership check at coroutine entry, so it
# holds regardless of lock/loop scheduling. Production symptom it fixes: the
# UI stuck at 94 % "Asking the VLM…" / "Generating summary…" because the
# persisted status kept reverting to detecting_clips.
_finalizing_jobs: set = set()

# Last scalar (main-bar) progress written per job. Lets a CONCURRENT-lane
# update (translation ticking 63-69% while clips own 80-97%) detect that it
# is behind the bar and become broadcast-only instead of walking the shared
# scalar backward. Pruned when the job leaves the pipeline.
_last_scalar_progress: dict = {}


async def _persist_complete_job(job_id: str, fields: dict) -> bool:
    """Force-persist the COMPLETE job state and verify it against the raw
    on-disk bytes, retrying a few times.

    Bypasses ``update_job_status`` (which silently no-ops when its internal
    load returns None, and writes to ``job.job_id``-derived path) by writing
    the canonical ``database._job_path(job_id)`` directly with synchronous
    I/O — so there is no ``await`` between the write and the verify read, and
    no concurrent task can interleave. Logs the exact cause (load-None,
    job_id mismatch, serialization error, or a stubborn revert) so a stuck
    job is never silent again.
    """
    import json as _json
    import os as _os
    import tempfile as _tf
    path = database._job_path(job_id)
    for attempt in range(1, 4):
        try:
            # CRITICAL: hold the SAME per-job lock that ``update_job_status``
            # and ``load_job`` take, across the whole load→write→verify cycle.
            # The earlier lock-free version raced and silently lost COMPLETE:
            # a clipper progress relay that passed the finalization gate just
            # before it was set, then ``await``-ed ``update_job_status`` and
            # loaded the *pre-COMPLETE* snapshot under the lock, could save
            # ``detecting_clips`` / 0-clips back AFTER this unlocked write
            # landed — clobbering the finished job with no log line (its
            # ``protect_terminal`` check saw the stale non-terminal snapshot
            # it had already loaded). Production symptom: "Pipeline complete"
            # logged, yet 30 s later the background clip-refresh load saw
            # ``DB job has 0 clips`` and the UI stayed stuck on "judging clip
            # candidates". Taking the lock serializes against that relay so
            # either the relay's detecting_clips write happens first (then we
            # overwrite it with COMPLETE) or it happens after (and its
            # ``protect_terminal`` correctly blocks the now-terminal job).
            async with database._get_lock(job_id):
                job = await database._load_job_unlocked(job_id)
                if job is None:
                    logger.error(
                        "[%s] finalize attempt %d: load returned None "
                        "(path=%s exists=%s) — cannot merge existing fields",
                        job_id, attempt, path, _os.path.exists(path))
                else:
                    _stored_id = getattr(job, "job_id", "")
                    if _stored_id != job_id:
                        logger.error(
                            "[%s] finalize: job.job_id mismatch (stored=%r) — forcing %r",
                            job_id, _stored_id, job_id)
                    job.job_id = job_id
                    for _k, _v in fields.items():
                        if hasattr(job, _k):
                            setattr(job, _k, _v)
                    try:
                        data = job.model_dump(mode="json")
                        if getattr(settings, "JOB_JSON_PRETTY", False):
                            payload = _json.dumps(
                                data, indent=2,
                                default=getattr(database, "_numpy_safe_default", None),
                            ).encode("utf-8")
                        else:
                            from backend.services import fastjson as _fastjson
                            payload = _fastjson.dumps_bytes(
                                data,
                                default=getattr(database, "_numpy_safe_default", None))
                    except Exception as _ser:
                        logger.error(
                            "[%s] finalize attempt %d: serialization failed: %r",
                            job_id, attempt, _ser, exc_info=True)
                        raise
                    _os.makedirs(_os.path.dirname(path), exist_ok=True)
                    fd, tmp = _tf.mkstemp(dir=_os.path.dirname(path), suffix=".tmp")
                    try:
                        with _os.fdopen(fd, "wb") as _f:
                            _f.write(payload)
                        _os.replace(tmp, path)
                    finally:
                        try:
                            if _os.path.exists(tmp):
                                _os.unlink(tmp)
                        except OSError:
                            pass
                    # This bypassed database._save_job_unlocked, so its job
                    # cache would otherwise keep serving the pre-COMPLETE
                    # object wherever mtime granularity is too coarse to
                    # catch the direct write. Drop the entry explicitly.
                    try:
                        database._invalidate_job_cache(job_id)
                    except Exception:
                        pass
                # Verify against the raw bytes (no model layer, no await),
                # still under the lock so no writer can interleave.
                disk_status = ""
                disk_clips = 0
                try:
                    with open(path, "r", encoding="utf-8") as _f:
                        _raw = _json.load(_f)
                    disk_status = _raw.get("status", "")
                    disk_clips = len(_raw.get("clips", []) or [])
                except Exception as _re:
                    logger.error("[%s] finalize attempt %d: raw read failed: %r",
                                 job_id, attempt, _re)
            if disk_status == JobStatus.COMPLETE.value:
                # Log success unconditionally (not just on retries) so a
                # future stuck-job report can confirm the write actually
                # landed instead of being silent on the happy path.
                logger.info(
                    "[%s] finalize: COMPLETE persisted on attempt %d (clips=%d)",
                    job_id, attempt, disk_clips)
                return True
            logger.warning(
                "[%s] finalize attempt %d: on-disk status=%r clips=%d (path=%s)",
                job_id, attempt, disk_status, disk_clips, path)
        except Exception as _e:
            logger.error("[%s] finalize attempt %d raised: %r",
                         job_id, attempt, _e, exc_info=True)
        await asyncio.sleep(0.4)
    return False


async def _update_progress(
    job_id: str, status: str, progress: int, message: str,
    protect_terminal: bool = True,
    heartbeat_label: str = "",
    lane: str = "",
):
    """Update job progress in DB and broadcast via WebSocket.
    If a cancel has been requested, raises CancelledError instead of
    writing a stale progress update that would overwrite the 'cancelled' status.

    ``protect_terminal`` defaults True so a progress write that lands after
    the COMPLETE save (e.g. a clipper progress callback relayed from the
    worker thread via ``run_coroutine_threadsafe``) cannot revert the job
    to ``detecting_clips`` and wipe the persisted clips / translated
    transcript. The one deliberate exception is the QUEUED reset at the
    top of ``run_analysis``, which re-runs a finished job and therefore
    passes ``protect_terminal=False``.

    ``lane`` marks a CONCURRENT-lane update (e.g. ``"translation"`` while the
    clips lane owns the main bar). The pipeline runs translation ∥ clip
    detection, and both used to write the ONE scalar progress — last writer
    wins, so the clips lane's 80-97% swallowed every translation tick and the
    UI showed a silent, frozen bar for the whole translate loop. A lane
    update whose percent is BEHIND the scalar becomes broadcast-only (the
    event still reaches the processing log and the lane chip, tagged with
    ``lane``/``lane_pct``); it only writes the scalar when it is actually
    ahead (i.e. it IS the critical path)."""
    if is_cancel_requested(job_id):
        raise CancelledError(f"Job {job_id} was cancelled by user")
    # Hard gate: once finalization starts, drop every non-terminal progress
    # write (queued clipper/perceiver relays included) so the COMPLETE status
    # cannot be reverted to detecting_clips.
    _status_str = status.value if hasattr(status, "value") else str(status)
    if job_id in _finalizing_jobs and _status_str not in (
            "complete", "failed", "cancelled"):
        # Post-complete lane work (deferred SEO) still narrates via its lane
        # events; scalar writes stay dropped.
        if not lane:
            return
    _scalar_write = True
    if lane and progress < _last_scalar_progress.get(job_id, 0):
        _scalar_write = False
    if job_id in _finalizing_jobs and _status_str not in (
            "complete", "failed", "cancelled"):
        _scalar_write = False
    if _scalar_write:
        await database.update_job_status(
            job_id,
            status=status,
            progress=progress,
            progress_message=message,
            protect_terminal=protect_terminal,
        )
        _last_scalar_progress[job_id] = max(
            _last_scalar_progress.get(job_id, 0), int(progress or 0))
    # Publish overall % onto the request context so outbound Ollama/Whisper calls
    # carry X-ClipAI-Progress — the Companion shows a live bar for the work it
    # serves. Broadcast-only lane events skip this: a lagging lane's percent
    # must not walk the Companion's bar backward.
    if _scalar_write:
        try:
            from backend.services.request_context import set_progress
            set_progress(progress)
            # Heartbeat the Companion so its live bar tracks the container even during
            # local-only stages (frame extraction/encode on the server GPU) when no
            # AI request reaches it. Throttled + fire-and-forget; no-op if unpaired.
            from backend.services import companion_progress
            companion_progress.heartbeat(progress)
        except Exception:
            pass
    status_str = status.value if hasattr(status, 'value') else str(status)
    _stage = _resolve_pipeline_stage(status_str, progress)
    _stage_start = _stage.get("start_pct", 0)
    _stage_end = _stage.get("end_pct", 100)
    _stage_range = max(1, _stage_end - _stage_start)
    _stage_pct = int(min(100, max(0, (progress - _stage_start) / _stage_range * 100)))
    _evt = {
        "type": "status",
        "status": status,
        "message": message,
        "stage_id": _stage.get("id", ""),
        "stage_label": _stage.get("label", ""),
        "stage_pct": _stage_pct,
        "stage_start": _stage_start,
        "stage_end": _stage_end,
    }
    if _scalar_write:
        _evt["progress"] = progress
    if lane:
        # Lane tag so the frontend renders a live chip beside the bar. No
        # lane_pct here: this progress value is the band-scaled SCALAR
        # (63-69% for translation), not the lane's own completion — the
        # message text carries the real "(n/total)" counts.
        _evt["lane"] = lane
    await broadcast_ws(job_id, _evt)
    # Touch heartbeat so it knows we just emitted a real update.
    # Use human-friendly stage names for heartbeat messages.
    hb = _heartbeats.get(job_id)
    if hb:
        _stage_labels = {
            "extracting_frames": "frame extraction",
            "transcribing": "transcription",
            "analyzing_scenes": "scene analysis",
            "generating_summary": "summary generation",
            "translating": "subtitle translation",
            "detecting_clips": "clip detection",
        }
        # ``heartbeat_label`` lets a caller override the status-derived label so
        # the heartbeat names the actual SUB-phase (e.g. "transcription" while
        # Whisper runs inside the ANALYZING_SCENES engine stage, instead of the
        # misleading "scene analysis"). Falls back to the per-status label.
        stage_label = heartbeat_label or _stage_labels.get(status_str, status_str)
        hb.touch(stage_label)


def _load_job_glossary(job_id: str) -> dict | None:
    """Load the per-job translation glossary if it exists.

    The glossary file is a JSON object mapping source terms to target
    terms, persisted at ``/data/uploads/{job_id}/glossary.json``.
    Returns None if no glossary is set or the file is malformed —
    translation continues without it.
    """
    path = f"/data/uploads/{job_id}/glossary.json"
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # Accept both ``{"terms": {...}}`` and ``{...}`` directly.
        if isinstance(data, dict) and "terms" in data and isinstance(data["terms"], dict):
            return {str(k): str(v) for k, v in data["terms"].items() if str(k).strip()}
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if str(k).strip() and not isinstance(v, (list, dict))}
    except Exception as e:
        logger.warning("[%s] glossary.json parse failed: %s", job_id, e)
    return None


def _slice_transcript_for_clip(segments: list, start_s: float, end_s: float) -> str:
    """Extract transcript text spoken during a clip's time window.

    Mirrors ``reframer_clipper._slice_transcript`` so the post-translation
    refresh produces the same shape (per-line ``[m:ss] text``) the bridge
    originally fed into caption / hook_text / title. Accepts both dicts
    and Pydantic models because the persisted ``translated_transcript``
    can be either depending on the call site that produced it.
    """
    lines = []
    for seg in segments or []:
        if hasattr(seg, "model_dump"):
            seg = seg.model_dump()
        seg_start = seg.get("start_sec", seg.get("start", 0)) or 0
        seg_end = seg.get("end_sec", seg.get("end", 0)) or 0
        if seg_end > start_s and seg_start < end_s:
            rel_start = max(0, seg_start - start_s)
            m, s = divmod(int(rel_start), 60)
            text = (seg.get("text") or "").strip()
            if text:
                lines.append(f"[{m}:{s:02d}] {text}")
    return "\n".join(lines) if lines else "(no speech in this segment)"


async def _refresh_clips_with_translation(
    job_id: str, translated: list, fallback_clips: Optional[list] = None,
) -> int:
    """Rebuild clip caption / hook_text / title from the translated transcript.

    Returns the number of clips updated. Mirrors the bridge's original
    fallback ladder (judge_title → vlm_hook → transcript) so clips end
    up in the same shape they would have had if translation had run
    BEFORE clip extraction. Only clips with usable VLM provenance are
    re-derived; legacy clips missing ``vlm_hook`` / ``judge_title`` are
    treated as pure-transcript and refreshed unconditionally so the
    Japanese caption gets replaced with the English one either way.

    When the fresh ``database.load_job`` snapshot lacks ``clips`` —
    occasionally seen in logs where the disk file round-trips clean
    in tests but reads back empty post-translation — fall back to
    the caller-supplied ``fallback_clips`` (the ``post_job.clips``
    captured at ``COMPLETE`` time) so the refresh still runs against
    the same dataset the rest of the pipeline used.
    """
    from backend.services.caption_text import strip_cue_timestamps
    job = await database.load_job(job_id)
    if job is None:
        logger.warning(
            "[%s] clip refresh: load_job returned None — skipping (translated=%d)",
            job_id, len(translated or []),
        )
        return 0, []
    source_clips = list(job.clips or [])
    used_fallback = False
    if not source_clips and fallback_clips:
        logger.warning(
            "[%s] clip refresh: DB job has 0 clips — using fallback list (n=%d)",
            job_id, len(fallback_clips),
        )
        source_clips = list(fallback_clips)
        used_fallback = True
    if not source_clips:
        return 0, []

    updated_clips = []
    changed = 0
    for clip in source_clips:
        clip_dict = clip.model_dump() if hasattr(clip, "model_dump") else dict(clip)
        start_s = float(clip_dict.get("start_time", 0.0) or 0.0)
        end_s = float(clip_dict.get("end_time", start_s) or start_s)
        if end_s <= start_s:
            updated_clips.append(clip_dict)
            continue

        new_slice = _slice_transcript_for_clip(translated, start_s, end_s)
        if new_slice == "(no speech in this segment)":
            # No transcript covers this clip — leave it alone.
            updated_clips.append(clip_dict)
            continue

        vlm_hook = (clip_dict.get("vlm_hook") or "").strip()
        vlm_reason = (clip_dict.get("vlm_reason") or "").strip()
        judge_title = (clip_dict.get("judge_title") or "").strip()
        idx = clip_dict.get("id", 0)

        # The slice carries inline ``[m:ss]`` cue markers; strip them from the
        # social-facing title/hook/caption (they are shown on cards and used as
        # on-screen overlays) while leaving the slice itself intact.
        new_title = judge_title or vlm_hook[:80] or (
            " ".join(strip_cue_timestamps(new_slice).split()[:8]) or f"Clip {idx}")
        # Prefer the TRANSLATED slice for the hook — vlm_hook is the VLM's
        # source-language line, so keeping it (as before) left every hook in the
        # source language even after translation. Use the first translated cue;
        # fall back to vlm_hook only when the slice is empty.
        _first_cue = new_slice.split("\n", 1)[0].strip() if new_slice else ""
        new_hook = strip_cue_timestamps(_first_cue)[:120] or vlm_hook or new_title
        new_caption = strip_cue_timestamps(new_slice)[:150] if new_slice else new_title
        new_why = vlm_reason or (
            "Strong audio/visual engagement signals across this window.")
        new_reasoning = vlm_reason or clip_dict.get("viral_score_reasoning", "")

        if (clip_dict.get("title") != new_title
                or clip_dict.get("hook_text") != new_hook
                or clip_dict.get("suggested_caption") != new_caption):
            changed += 1
            clip_dict["title"] = new_title
            clip_dict["hook_text"] = new_hook
            clip_dict["suggested_caption"] = new_caption
            clip_dict["why_this_works"] = new_why
            if new_reasoning:
                clip_dict["viral_score_reasoning"] = new_reasoning
        updated_clips.append(clip_dict)

    # Persist when anything changed OR when we ran against the in-process
    # fallback list — in the fallback case the DB has 0 clips on read, so
    # we need to write the source_clips back regardless of whether any
    # captions were rebuilt (the caller's whole reason for threading the
    # fallback through was to restore the DB state).
    if changed > 0 or used_fallback:
        # Persist ONLY the clips — no status pin. This now runs from
        # ``_run_post_clip_followups`` BEFORE the COMPLETE save (translation was
        # decoupled to run ahead of clip extraction), so the job is not yet
        # terminal; pinning COMPLETE here would prematurely finalize it ahead of
        # the authoritative ``_persist_complete_job`` save. ``update_job_status``
        # merges, so the current (TRANSLATING / DETECTING_CLIPS) status stands.
        await database.update_job_status(job_id, clips=updated_clips)
        logger.info(
            "[%s] Refreshed %d/%d clip captions/hooks/titles from translated transcript"
            "%s",
            job_id, changed, len(updated_clips),
            " (restored from in-process fallback)" if used_fallback else "",
        )
    # Return the rebuilt list so the caller can hand the SAME (target-language)
    # clips straight to Auto-SEO — the DB round-trip reads back 0 clips during
    # post-processing, so without this the SEO step would re-load the STALE
    # source-language fallback and clobber these captions/hooks/titles.
    return changed, updated_clips


def _seo_clean(s) -> str:
    """A trimmed string with placeholder echoes removed (empty if useless)."""
    s = (s or "").strip()
    if not s:
        return ""
    low = s.lower()
    if "no speech" in low or low.startswith("clip ") or low in {"highlight", "untitled clip"}:
        return ""
    return s


def _is_timestamp_title(s) -> bool:
    """True when a title is essentially just a time code ("3:20", "at 10:05",
    "highlight at 1:02") — a timestamp is not a description."""
    import re as _re
    t = (s or "").strip().lower()
    if not t:
        return False
    return bool(_re.fullmatch(
        r"(?:(?:highlight|clip|moment|scene|part|at|@)[\s\-–—@:#]*)*"
        r"\d{1,2}:\d{2}(?:\s*[-–—]\s*\d{1,2}:\d{2})?", t))


def _first_sentence(text: str, min_len: int = 12) -> str:
    """The first substantial sentence/line of ``text`` (for a title/caption)."""
    for part in (text or "").replace("\n", ". ").split(". "):
        part = part.strip().strip("-–—•").strip()
        if len(part) >= min_len:
            return part
    t = (text or "").strip()
    return t if len(t) >= min_len else ""


def _clip_visual_context(clip_dict: dict) -> str:
    """The best CLIP-SPECIFIC descriptive material for a clip, drawn from the
    vision/editorial pass that flagged it — used to ground SEO copy on what
    actually happens in THIS clip (not the whole video), and as the source
    for a descriptive title when there is no dialogue.

    Order reflects descriptiveness: the VLM hook + reason describe the on-
    screen moment; the judge title + why-it-works add the editorial angle."""
    parts = []
    for key, label in (("vlm_hook", "On-screen hook"),
                       ("vlm_reason", "Why it stands out"),
                       ("judge_title", "Editorial angle"),
                       ("why_this_works", "Engagement")):
        v = _seo_clean(clip_dict.get(key))
        if v:
            parts.append(f"{label}: {v}")
    return "\n".join(parts)


def _fallback_seo_title(clip_dict: dict, video_summary: str, job) -> str:
    """Deterministic, DESCRIPTIVE SEO title for a clip whose LLM SEO failed or
    came back empty / as a "no speech" echo.

    Ladder — clip-specific first, always a real phrase, NEVER a bare
    "highlight at 3:20": the clip's own title → its VLM hook (the on-screen
    moment) → its hook line / caption → the first sentence of the VLM reason
    or why-it-works → the video's opening subject sentence. Titles carry no
    timestamp — a timestamp isn't a description."""
    # 1. A real, non-generic clip title the pipeline already derived.
    for key in ("title", "vlm_hook", "hook_text", "suggested_caption"):
        v = _seo_clean(clip_dict.get(key))
        if v:
            return _first_sentence(v, min_len=6)[:80] or v[:80]
    # 2. First substantial sentence of the editorial reasoning (describes
    #    the moment even with no dialogue).
    for key in ("vlm_reason", "why_this_works", "viral_score_reasoning"):
        s = _first_sentence(_seo_clean(clip_dict.get(key)))
        if s:
            return s[:80]
    # 3. Topical: the video's opening subject sentence (still describes the
    #    content, unlike a bare timestamp).
    s = _first_sentence(video_summary)
    if s:
        return s[:80]
    # 4. Last resort — the source title, still no timestamp noise.
    base = os.path.splitext(str(getattr(job, "filename", "") or ""))[0].strip()
    return (base[:80] if base else "Untitled clip")


async def _auto_generate_clip_seo(
    job_id: str, transcript: list, orchestrator,
    fallback_clips: Optional[list] = None,
    output_language: str = "",
) -> tuple[int, int]:
    """Generate SEO (title / description / tags / platform_tips) for every
    clip in the background after analysis completes.

    Without this, every clip card on the Viral Clips page shows raw
    transcript snippets ("[0:29] We've been waiting...") instead of a
    real SEO-ready title and caption. The manual "Generate SEO" button
    on the ClipSEO page still works for regenerating or targeting
    additional platforms — this helper just seeds the primary-platform
    SEO automatically so the first-load experience matches what a user
    would expect from a clip-generator product.

    Runs the per-platform prompt + the platform-cap validator from
    ``prompts.py`` so the generated copy stays inside the platform's
    actual character limits. Per-clip failures are logged but never
    abort the loop — partial success is better than nothing.

    Returns (generated_count, failed_count).
    """
    from backend.models import ClipSEO
    from backend.services.prompts import (
        load_prompts,
        build_platform_seo_prompt,
        enforce_platform_caps,
        PLATFORM_PROFILES,
    )

    def _resolve(raw: str | None) -> str:
        candidate = (raw or "").strip().lower().replace("-", "_")
        aliases = {
            "youtube_short": "youtube_shorts", "shorts": "youtube_shorts",
            "yt_shorts": "youtube_shorts", "yt": "youtube",
            "youtube_long": "youtube", "youtube_longform": "youtube",
            "ig": "instagram", "instagram_reels": "reels", "ig_reels": "reels",
            "fb": "facebook", "twitter": "x", "li": "linkedin", "both": "tiktok",
        }
        candidate = aliases.get(candidate, candidate)
        return candidate if candidate in PLATFORM_PROFILES else "tiktok"

    def _slice(start_s: float, end_s: float) -> str:
        lines = []
        for s in (transcript or []):
            ss = s.model_dump() if hasattr(s, "model_dump") else s
            seg_start = ss.get("start_sec", ss.get("start", 0)) or 0
            seg_end = ss.get("end_sec", ss.get("end", 0)) or 0
            if seg_end > start_s and seg_start < end_s:
                text = (ss.get("text") or "").strip()
                speaker = (ss.get("speaker") or "").strip()
                if text:
                    lines.append(f"{speaker}: {text}" if speaker else text)
        return "\n".join(lines)

    job = await database.load_job(job_id)
    if job is None:
        logger.info(
            "[%s] Auto-SEO skipped early: job_loaded=False, clip_count=0",
            job_id,
        )
        return (0, 0, list(fallback_clips or []))
    # When the fresh DB snapshot has 0 clips but the caller threaded
    # through the post-COMPLETE list, run against that — otherwise the
    # cards on the Viral Clips page ship as bare transcript snippets
    # for every job whose disk file round-trips empty here. The
    # round-trip works in isolated tests, but at least one production
    # job lost its clips between the COMPLETE save and the SEO load
    # (clipai_logs_20260527_000705.log line ~902).
    source_clips = list(job.clips or [])
    if not source_clips and fallback_clips:
        logger.warning(
            "[%s] Auto-SEO: DB job has 0 clips — using fallback list (n=%d)",
            job_id, len(fallback_clips),
        )
        # Use a local list rather than mutating ``job.clips``. The field
        # is typed ``list[ClipCandidate]`` on JobResult but ``fallback_clips``
        # is plain dicts from ``to_fez_clips``; Pydantic v2 silently accepts
        # the raw-dict assignment today (no ``validate_assignment``), but
        # writing a list[dict] into a typed-list field corrupts the next
        # ``model_dump`` round-trip and emits the
        # ``PydanticSerializationUnexpectedValue`` warning. The trailing
        # ``update_job_status(clips=updated_clips)`` already persists
        # updated_clips directly — no need to touch ``job.clips``.
        source_clips = list(fallback_clips)
    if not source_clips:
        logger.info(
            "[%s] Auto-SEO skipped early: job_loaded=True, clip_count=0",
            job_id,
        )
        return (0, 0, [])
    logger.info(
        "[%s] Auto-SEO starting on %d clips, %d transcript segments",
        job_id, len(source_clips), len(transcript or []),
    )
    # Re-label the keepalive so the multi-minute SEO pass reads as
    # "SEO generation" instead of the stale "clip detection" (the status stays
    # detecting_clips through here — see _run_post_clip_followups).
    set_heartbeat_stage(job_id, "SEO generation")

    video_summary = ""
    if job.summary:
        video_summary = job.summary.overview
        if job.summary.key_topics:
            video_summary += "\nTopics: " + ", ".join(job.summary.key_topics)

    # Cache the per-platform prompt strings so we don't rebuild the
    # ~2 kB template for every clip.
    prompt_cache: dict[str, str] = {}
    base_prompts = load_prompts()

    # Fetch TODAY's structured trend brief once (daily-cached, fail-soft) so
    # every clip's SEO — title, caption, tags, keywords, hook — reflects what's
    # actually trending right now, not the model's stale guesses. Genre-keyed:
    # the summary's content_category selects a genre-specific brief (cached
    # independently of the generic one warmed at job start).
    _trend_struct = None
    _trend_source = "off"
    try:
        from backend.services.trend_brief import get_trend_brief_struct
        _genre = ""
        if job.summary is not None:
            _genre = (getattr(job.summary, "content_category", "") or "").strip()
        _trend_struct = await get_trend_brief_struct("both", _genre)
        if _trend_struct is not None:
            _trend_source = _trend_struct.source
    except Exception as _tb_err:
        logger.debug("[%s] live trend brief unavailable (%s) — SEO uses evergreen "
                     "patterns", job_id, _tb_err)

    # Truth in output: say ONCE at stage start where the trend data came from
    # (live research vs static fallback) so "live SEO" is never silently
    # evergreen.
    try:
        await broadcast_ws(job_id, {
            "type": "status",
            "message": f"Generating SEO for clips… (live trends: {_trend_source})",
            "stage_id": "seo",
            "lane": "seo",
        })
    except Exception:
        pass

    # ── Plan phase (serial, no I/O): decide per clip whether SEO is needed,
    # slice its transcript, and pre-build the per-platform prompts. Keeping
    # this synchronous means the concurrent phase below shares NO mutable
    # state except its own clip_dict (mutated in place, one owner each).
    generated = 0
    failed = 0
    updated_clips: list = []
    work: list = []   # (clip_dict, platform, clip_transcript)
    for clip in source_clips:
        clip_dict = clip.model_dump() if hasattr(clip, "model_dump") else dict(clip)
        updated_clips.append(clip_dict)
        platform = _resolve(clip_dict.get("platform"))

        # Skip clips that already carry SEO for this platform — the
        # ClipSEO page might have generated it before this background
        # job ran, and we shouldn't overwrite user edits.
        existing = (clip_dict.get("seo_by_platform") or {}).get(platform)
        if existing and (existing.get("title") if isinstance(existing, dict)
                         else getattr(existing, "title", "")):
            continue
        if clip_dict.get("seo_title") and platform == _resolve(clip_dict.get("platform")):
            # Legacy SEO already populated for this platform.
            continue

        start_s = float(clip_dict.get("start_time", 0.0) or 0.0)
        end_s = float(clip_dict.get("end_time", start_s) or start_s)
        _speech = _slice(start_s, end_s)
        _visual = _clip_visual_context(clip_dict)
        if _speech:
            # There IS dialogue: lead with it, but still append the clip's
            # visual/editorial context so the title can reference what's
            # on screen, not only what's said.
            clip_transcript = _speech
            if _visual:
                clip_transcript += "\n\n[VISUAL CONTEXT for this clip]\n" + _visual
        elif _visual:
            # No dialogue but the vision/editorial pass described the moment —
            # write the SEO FROM that, so the title describes the actual clip.
            clip_transcript = (
                "[This clip has no spoken dialogue — it's a visual / action / "
                "music moment. Base the title, caption and hook on what happens "
                "ON SCREEN, described below. Do NOT mention the absence of "
                "speech.]\n" + _visual)
        else:
            # No dialogue and no per-clip description — fall back to the video
            # summary, still steering away from a generic "no speech" title.
            clip_transcript = (
                "[This clip has no spoken dialogue. Write a specific, "
                "descriptive title and caption from the video's subject below; "
                "do NOT mention the absence of speech or use a timestamp as a "
                "title.]\n" + (video_summary[:600] if video_summary else ""))

        if platform not in prompt_cache:
            # Inject ONLY this platform's section of the structured brief —
            # LinkedIn copy shaped by TikTok trends wins on neither platform.
            _plat_section = ""
            try:
                from backend.services.trend_brief import render_platform_section
                _plat_section = render_platform_section(_trend_struct, platform)
            except Exception:
                pass
            prompt_cache[platform] = build_platform_seo_prompt(
                platform, trend_brief=_plat_section,
                output_language=output_language)
        work.append((clip_dict, platform, clip_transcript))

    # ── Generate phase: bounded-concurrency fan-out. Each clip's SEO is one
    # independent LLM round-trip, so running them serially made the stage's
    # wall-clock N × provider latency. A small semaphore (SEO_PARALLEL_MAX)
    # runs a few at once — cloud providers absorb it trivially; a local
    # Ollama simply queues requests server-side, so it is never SLOWER than
    # the serial order. Results are identical per clip: same prompt, same
    # caps, same fail-soft handling; updated_clips keeps the source order
    # because each worker mutates only its own pre-inserted dict.
    _seo_total = len(work)
    _done = 0
    _sem = asyncio.Semaphore(max(1, int(getattr(settings, "SEO_PARALLEL_MAX", 4))))

    async def _gen_one(clip_dict: dict, platform: str, clip_transcript: str):
        nonlocal generated, failed, _done
        custom_prompts = base_prompts.model_copy(
            update={"seo": prompt_cache[platform]})
        # Re-bind a fresh orchestrator with the per-platform prompt for this
        # single call. The constructor is cheap (no I/O), and per-task
        # instances mean no shared provider state across concurrent calls.
        from backend.services.ai_orchestrator import AIOrchestrator
        platform_orch = AIOrchestrator(
            ws_broadcast=broadcast_ws, custom_prompts=custom_prompts,
        )
        async with _sem:
            try:
                # Bounded retry over TRANSIENT provider outages. Measured: a
                # mid-stage Ollama death (Windows paging-file exhaustion)
                # returned 502s for ~10 seconds while the Companion's
                # supervisor restarted the daemon — and 4 of 12 clips shipped
                # without SEO for want of one retry. Backoff spans the
                # restart window; a genuinely down provider still fails after
                # the last attempt and the deterministic fallback title
                # sweep below covers the clip.
                _attempts = max(1, int(getattr(settings, "SEO_RETRY_ATTEMPTS", 3)))
                for _try in range(_attempts):
                    try:
                        seo, provider = await platform_orch.generate_seo(
                            clip_title=clip_dict.get("title", ""),
                            clip_transcript=clip_transcript,
                            video_summary=video_summary,
                            platform=platform,
                            job_id=job_id,
                        )
                        break
                    except Exception as _seo_e:
                        if _try + 1 >= _attempts:
                            raise
                        _delay = 5.0 * (2 ** _try)
                        logger.info(
                            "[%s] SEO for clip %s (%s) failed (%s) — provider "
                            "may be restarting; retrying in %.0fs (%d/%d)",
                            job_id, clip_dict.get("id"), platform, _seo_e,
                            _delay, _try + 1, _attempts - 1)
                        await asyncio.sleep(_delay)
                _brief_tags = []
                try:
                    from backend.services.trend_brief import _requested_platform_keys
                    if _trend_struct is not None:
                        _sec = (_trend_struct.platforms or {}).get(
                            _requested_platform_keys(platform)[0])
                        _brief_tags = list(getattr(_sec, "hashtags", []) or [])
                except Exception:
                    pass
                capped = enforce_platform_caps(seo.model_dump(), platform,
                                               brief_hashtags=_brief_tags)
                # Re-apply the job's roster corrections to the GENERATED copy:
                # the SEO model reads the corrected transcript but can still
                # re-garble a name it "knows" phonetically — a title shipping
                # "Gundarium" after the subtitles were fixed to Gundanium is
                # exactly the regression this closes. Deterministic
                # word-boundary replaces; no-op when no roster ran.
                try:
                    from backend.services.canonical_names import (
                        apply_roster_corrections as _arc,
                        roster_corrections_for_job as _rcfj)
                    _ros = _rcfj(job_id)
                    if _ros:
                        _fixed, _nf = _arc(
                            [capped.get("title", ""), capped.get("description", ""),
                             capped.get("platform_tips", "")], _ros)
                        if _nf:
                            capped["title"], capped["description"], \
                                capped["platform_tips"] = _fixed
                        _tags, _nt = _arc(list(capped.get("tags") or []), _ros)
                        if _nt:
                            capped["tags"] = _tags
                except Exception:
                    pass
                # Guard: a generated title must be real, DESCRIPTIVE copy.
                # Empty, a "no speech" echo, a bare "Clip N" / "Highlight", or
                # a title that's just a timestamp is replaced with the
                # descriptive deterministic fallback.
                if not _seo_clean(capped.get("title")) or _is_timestamp_title(capped.get("title")):
                    capped["title"] = _fallback_seo_title(
                        clip_dict, video_summary, job)
                seo_record = ClipSEO(**capped)
                seo_by_plat = dict(clip_dict.get("seo_by_platform") or {})
                seo_by_plat[platform] = seo_record.model_dump()
                clip_dict["seo_by_platform"] = seo_by_plat
                # Mirror into legacy single-platform fields so any reader
                # that still expects ``clip.seo_title`` keeps working.
                clip_dict["seo_title"] = capped.get("title", "")
                clip_dict["seo_description"] = capped.get("description", "")
                clip_dict["seo_tags"] = capped.get("tags", [])
                clip_dict["seo_platform_tips"] = capped.get("platform_tips", "")
                generated += 1
            except Exception as e:
                logger.warning(
                    "[%s] Auto-SEO generation failed for clip %s (%s/%s)",
                    job_id, clip_dict.get("id"), platform, e,
                )
                failed += 1
        # Visible, throttled progress so the activity log shows the SEO pass
        # advancing instead of a silent multi-minute gap (the bar already sits
        # at ~98% post-export; this only updates the message line + keepalive).
        _done += 1
        if _done == 1 or _done % 8 == 0 or _done == _seo_total:
            set_heartbeat_stage(job_id, "SEO generation")
            try:
                await broadcast_ws(job_id, {
                    "type": "status",
                    "message": f"Generating SEO for clips… ({_done}/{_seo_total})",
                    "stage_id": "seo",
                    "lane": "seo",
                    "lane_pct": int(_done / max(1, _seo_total) * 100),
                })
            except Exception:
                pass

    if work:
        await asyncio.gather(*(_gen_one(cd, p, t) for cd, p, t in work))

    # ── Guarantee sweep: EVERY clip ends with a DESCRIPTIVE SEO title ──
    # A failed LLM call (timeout, provider outage) leaves seo_title empty and
    # the clip card renders as a bare transcript snippet — or worse, a stale
    # "(no speech…)" placeholder or a bare timestamp survives. Fill/upgrade the
    # gaps deterministically; never overwrite real, descriptive copy.
    _swept = 0
    for clip_dict in updated_clips:
        if not _seo_clean(clip_dict.get("seo_title")) or _is_timestamp_title(clip_dict.get("seo_title")):
            clip_dict["seo_title"] = _fallback_seo_title(
                clip_dict, video_summary, job)
            _swept += 1
        for _fld in ("title", "suggested_caption", "hook_text"):
            _v = (clip_dict.get(_fld) or "").strip()
            if not _v or "no speech" in _v.lower():
                clip_dict[_fld] = (clip_dict["seo_title"] if _fld == "title"
                                   else clip_dict.get("seo_title") or _v or "")
                _swept += 1
    if _swept:
        logger.info("[%s] Auto-SEO sweep: filled %d empty/placeholder "
                    "title/caption field(s) deterministically", job_id, _swept)
        await database.update_job_status(job_id, clips=updated_clips)

    if generated > 0 or failed > 0:
        await database.update_job_status(job_id, clips=updated_clips)
        logger.info(
            "[%s] Auto-SEO complete: %d generated, %d failed (%d clips total)",
            job_id, generated, failed, len(updated_clips),
        )
    else:
        # Loop ran but every clip was skipped (already had SEO). Log it
        # so "SEO generated for 0 clips" isn't a black box.
        logger.info(
            "[%s] Auto-SEO: all %d clips already had SEO, nothing to generate",
            job_id, len(updated_clips),
        )
    # Return the SEO'd list so the caller persists THESE (target-language
    # caption/hook/title carried from source_clips + the SEO fields) in the
    # COMPLETE save, instead of re-reading 0 clips from the DB.
    return (generated, failed, updated_clips)


async def _polish_transcript_loop(
    job_id: str,
    transcript: list,
    orchestrator,
    correction_lang: str,
    mode: str = "asr",
    model_override: Optional[str] = None,
) -> tuple[list, Optional[dict]]:
    """Run the LLM polish + readability loop on a transcript.

    ``model_override`` pins the polish LLM to a specific model — the subtitle
    pipeline passes the dedicated translation model so polishing runs on the
    translation AI (not the editorial model, which is reserved for SEO +
    summaries). None uses the editorial model.

    Returns ``(polished_models, best_readability_report)``. On any
    failure, returns ``(original_as_models, None)`` so callers can
    treat polishing as best-effort. Used both synchronously from
    ``_run_analysis_inner`` (so the readability splitter sees punctuated
    Japanese / Chinese text) and asynchronously from
    ``_background_post_processing`` if a critical-path run is skipped.

    ``mode='translation'`` post-edits ALREADY-translated subtitles toward
    natural phrasing (preserve meaning + timing, never re-translate into another
    language); the default ``mode='asr'`` is the Whisper-accuracy correction
    profile. (The translation post-edit now runs as a dedicated source-aligned
    pass in ``_background_post_processing``; this loop stays mode-agnostic.)
    """
    from backend.models import TranscriptSegment as _TS

    def _to_models(items):
        out = []
        for t in (items or []):
            if isinstance(t, _TS):
                out.append(t)
            elif isinstance(t, dict):
                try:
                    out.append(_TS(**t))
                except Exception:
                    continue
        return out

    if not transcript or not settings.AI_TRANSCRIPT_CORRECTION:
        return _to_models(transcript), None
    if not getattr(settings, "TRANSCRIPT_POLISHING_ENABLED", True) or orchestrator is None:
        return _to_models(transcript), None

    from backend.services.transcript_polisher import correct_transcript
    from backend.services.compat_stubs import _adaptive_batch_size
    from backend.services.subtitle_formatter import (
        enforce_readability, compute_readability_report,
    )

    polished_models = _to_models(transcript)
    if not polished_models:
        return polished_models, None

    _polish_info = orchestrator.get_editorial_model_info()
    _batch_size = _adaptive_batch_size(len(polished_models))
    _total_batches = -(-len(polished_models) // _batch_size)
    _per_batch = 150 if _polish_info.get("is_thinking") else 90
    # When polishing runs on the (larger) translation model it may sit on CPU on
    # a small card, so its batches are slower — widen the per-batch budget so a
    # slow-but-progressing batch isn't killed and dropped to raw text.
    if model_override:
        _per_batch = max(
            _per_batch,
            int(getattr(settings, "SUBTITLE_POLISH_TRANSLATION_SECONDS_PER_BATCH", 180)),
        )
    _estimated_time = (_total_batches * _per_batch) * 1.5
    _correction_timeout = max(180, min(1800, int(_estimated_time) + 60))
    logger.info(
        "[%s] Polishing timeout: %ds (segments=%d, batches=%d, per_batch=%ds, lang=%s, model=%s)",
        job_id, _correction_timeout, len(polished_models), _total_batches,
        _per_batch, correction_lang or "auto", model_override or "editorial",
    )

    target_score = float(getattr(settings, "TRANSCRIPT_READABILITY_TARGET", 90.0))
    max_passes = int(getattr(settings, "TRANSCRIPT_READABILITY_MAX_PASSES", 3))
    # Additional-pass gates. A pass that barely changes anything predicts the
    # next pass won't either — the observed failure burned 3 × 600 s budgets
    # changing 21/1003, then 12, then 15 cues. min_yield stops that; the loop
    # budget caps total wall time across passes regardless.
    _min_yield = max(0.0, float(getattr(settings, "TRANSCRIPT_POLISH_MIN_YIELD_PCT", 2.0))) / 100.0
    _loop_budget_s = float(getattr(settings, "SUBTITLE_POLISH_LOOP_MAX_S", 900.0))
    _loop_started = _time.monotonic()
    best_models = list(polished_models)
    best_report: Optional[dict] = None
    _last_pass_s = 0.0
    for _pass in range(1, max_passes + 1):
        _pre_pass_texts = [(getattr(m, "text", "") or "") for m in polished_models]
        _pass_started = _time.monotonic()
        try:
            polished_models = await asyncio.wait_for(
                correct_transcript(
                    polished_models,
                    orchestrator,
                    job_id=job_id,
                    language=correction_lang,
                    mode=mode,
                    model_override=model_override,
                ),
                timeout=_correction_timeout,
            )
            polished_models = _to_models(polished_models)
        except Exception as _pe:
            logger.warning(
                "[%s] Polish pass %d failed (%s) — keeping previous text",
                job_id, _pass, _pe,
            )

        if getattr(settings, "SUBTITLE_CPS_ENFORCEMENT", False) and polished_models:
            try:
                polished_models = enforce_readability(
                    list(polished_models),
                    max_cps=float(getattr(settings, "SUBTITLE_MAX_CPS", 20.0)),
                    max_chars_per_line=int(getattr(settings, "SUBTITLE_MAX_CHARS_PER_LINE", 42)),
                    min_duration_ms=int(getattr(settings, "SUBTITLE_MIN_DURATION_MS", 833)),
                    max_duration_ms=int(getattr(settings, "SUBTITLE_MAX_DURATION_MS", 9000)),
                    smart_line_breaks=bool(getattr(settings, "SUBTITLE_SMART_LINE_BREAKS", True)),
                )
            except Exception as _rd_err:
                logger.warning("[%s] Readability enforcement failed (%s) — using unmodified polish",
                               job_id, _rd_err)

        try:
            pass_report = compute_readability_report(list(polished_models))
        except Exception:
            pass_report = None

        if pass_report and (
            best_report is None or pass_report.get("score", 0) > best_report.get("score", 0)
        ):
            best_report = pass_report
            best_models = list(polished_models)

        _score = pass_report.get("score") if pass_report else None
        logger.info(
            "[%s] Polish pass %d/%d → readability %s%s",
            job_id, _pass, max_passes,
            f"{_score:.1f}/100" if _score is not None else "(no score)",
            " ✓ target met" if _score is not None and _score >= target_score else "",
        )
        if _score is not None and _score >= target_score:
            break
        # Diminishing-returns stop: fraction of cues the pass actually changed.
        _post = [(getattr(m, "text", "") or "") for m in polished_models]
        _changed = sum(1 for a, b in zip(_pre_pass_texts, _post) if a != b)
        _n = max(1, len(_post))
        if (_pass < max_passes and len(_pre_pass_texts) == len(_post)
                and (_changed / _n) < _min_yield):
            logger.info(
                "[%s] Polish pass %d changed only %d/%d cues (<%.1f%%) — "
                "stopping further passes (diminishing returns)",
                job_id, _pass, _changed, _n, _min_yield * 100)
            break
        _elapsed = _time.monotonic() - _loop_started
        _last_pass_s = _time.monotonic() - _pass_started
        if _pass < max_passes and _loop_budget_s > 0 and _elapsed >= _loop_budget_s:
            logger.info(
                "[%s] Polish loop wall budget reached (%.0fs ≥ %.0fs) after "
                "pass %d — keeping best result so far",
                job_id, _elapsed, _loop_budget_s, _pass)
            break
        # The budget check above only fires BETWEEN passes, so a pass that
        # itself overran (e.g. grinding through provider timeouts) used to
        # launch another just-as-slow pass anyway — a real run burned 1540s
        # against a 900s budget that way. Project the next pass from the one
        # that just finished and stop when it can't fit.
        if (_pass < max_passes and _loop_budget_s > 0
                and _elapsed + _last_pass_s > _loop_budget_s):
            logger.info(
                "[%s] Polish pass %d took %.0fs — a further pass would "
                "overrun the %.0fs loop budget (%.0fs elapsed); keeping "
                "best result so far",
                job_id, _pass, _last_pass_s, _loop_budget_s, _elapsed)
            break

    return best_models, best_report


def _resanitize_after_merge(rows: list, target_lang: str, job_id: str) -> list:
    """Re-run the cue-level cleanup chain over a track that gained cues after
    the main pipeline already sanitized it.

    The post-COMPLETE gap recovery merges into the SHIPPED translated track
    roughly nine minutes after those passes ran and four minutes before the SRT
    is written, so every cue it adds reached the viewer having been screened
    only for voiced audio. A measured run added 27 cues that way and paid for
    it across the board: +28 cues over the professional reference (the track
    was at 351 against the reference's 347 before the merge), +28 of the
    over-fast cues, 9 of 15 sub-minimum cues, and duplicate restatements of
    dialogue already captioned seconds earlier.

    Runs the passes whose judgement is per-cue and therefore still correct on a
    changed track. Deliberately NOT re-run: the theme collapse, which makes one
    whole-track decision about where the songs are — re-deciding that against a
    mutated track is the exact shape of the regression that deleted a minute of
    narration two runs ago, and the recovery cannot move a theme boundary
    anyway. Fail-soft: any pass that raises leaves the track as it was."""
    from backend.services.transcript_sanitize import (
        drop_junk_cues, drop_recovered_near_theme_markers,
        drop_repetition_bursts, drop_restatement_cues,
        merge_transcript_fragments, normalize_markers, sanitize_translated_transcript,
        split_run_on_cues, suppress_echo_cues)

    out = rows
    try:
        out, _notes = normalize_markers(out)
        if _notes:
            logger.info("[%s] Post-merge markers: %s", job_id, "; ".join(_notes[:6]))
        # A recovered cue inside a collapsed song's region is lyric/credit
        # residue by construction — the collapse already decided where the
        # song is, and this merge runs AFTER that decision. A measured run
        # shipped the ED's credit-card readouts ("Lyrics by…") exactly this
        # way. Preview-shaped cues survive (next-episode narration is real).
        _n0 = len(out)
        out, _tm = drop_recovered_near_theme_markers(out)
        if _tm:
            logger.info(
                "[%s] Post-merge theme-window guard: %d → %d cue(s), "
                "dropped %s", job_id, _n0, len(out), "; ".join(_tm[:6]))
        # Recovered-only: a cue added to fill a hole that instead re-states its
        # neighbours is residue by construction. The same test applied to the
        # whole track deletes real dialogue, so it is scoped by provenance.
        _n0 = len(out)
        out, _rest = drop_restatement_cues(out)
        if _rest:
            logger.info("[%s] Post-merge restatements: %d → %d cue(s), dropped %s",
                        job_id, _n0, len(out), "; ".join(_rest[:6]))
        _n0 = len(out)
        out, _b = drop_repetition_bursts(out)
        if _b:
            logger.info("[%s] Post-merge repetition bursts: %d → %d cue(s), dropped %s",
                        job_id, _n0, len(out), "; ".join(_b[:6]))
        _n0 = len(out)
        out, _e = suppress_echo_cues(out)
        if _e:
            logger.info("[%s] Post-merge echo suppression: %d → %d cue(s), dropped %s",
                        job_id, _n0, len(out), "; ".join(_e[:6]))
        _n0 = len(out)
        out, _j = drop_junk_cues(out)
        if _j:
            logger.info("[%s] Post-merge junk filter: %d → %d cue(s), dropped %s",
                        job_id, _n0, len(out), "; ".join(_j[:6]))
        # Source-script residue. The garble net that catches this runs inside
        # the untranslated-cleanup pass, which last spoke eight minutes before
        # the merge and truthfully reported "0% source-script remaining" about
        # the track as it then stood. The merge then added a cue reading
        # "Zexu S特殊 Acknowledged Zechs…" — only 4% CJK by character, so the
        # 30%-ratio test in sanitize_translated_transcript declines it too.
        # Only the remnant check is used here, never the full garble_reason:
        # its word-salad and romaji-leak arms are far broader, and this track
        # is already short of the reference on coverage.
        try:
            from backend.services.translator import _cjk_remnant_reason
            _kept, _cjk = [], []
            for _r in out:
                _t = (_r.get("text") if isinstance(_r, dict)
                      else getattr(_r, "text", "")) or ""
                if _t.strip() and _cjk_remnant_reason(_t):
                    _cjk.append(f"{_t[:40]!r}")
                    continue
                _kept.append(_r)
            if _cjk:
                logger.info(
                    "[%s] Post-merge CJK remnants: %d → %d cue(s), dropped %s",
                    job_id, len(out), len(_kept), "; ".join(_cjk[:4]))
                out = _kept
        except Exception:
            pass
        _san, _ch = sanitize_translated_transcript(out, target_lang)
        if _ch:
            out = _san
        _m, _ch = merge_transcript_fragments(out, target_lang)
        if _ch:
            logger.info("[%s] Post-merge fragment merge: %d → %d cue(s)",
                        job_id, len(out), len(_m))
            out = _m
        if bool(getattr(settings, "TRANSCRIPT_SPLIT_RUNON_CUES", True)):
            _s, _ch = split_run_on_cues(out, target_lang)
            if _ch:
                logger.info("[%s] Post-merge run-on split: %d → %d cue(s)",
                            job_id, len(out), len(_s))
                out = _s
        # Glossary respell LAST, over the merged text. The main-track respell
        # ran eight minutes before this merge and never saw the cues it
        # added: a measured run's "Mr. Dorlian" ×4 were all recovery-merged
        # AFTER that pass, so the alias table that fixes them ("dorian" →
        # Darlian, 0.92) sat unused while they shipped. Same authority, same
        # guards, applied to the track as it will actually be written.
        try:
            from backend.services.canonical_names import (
                kana_aliases_for_job, respell_text_from_glossary,
                series_glossary_for_job)
            _gloss = series_glossary_for_job(job_id)
            if _gloss:
                _texts = [((r.get("text") if isinstance(r, dict)
                            else getattr(r, "text", "")) or "") for r in out]
                _new, _n, _samples = respell_text_from_glossary(
                    _texts, _gloss, aliases=kana_aliases_for_job(job_id))
                if _n:
                    for _r, _t in zip(out, _new):
                        if isinstance(_r, dict):
                            _r["text"] = _t
                        else:
                            setattr(_r, "text", _t)
                    logger.info(
                        "[%s] Post-merge glossary respell: %d name(s): %s",
                        job_id, _n, "; ".join(_samples))
        except Exception as _gr_e:
            logger.debug("[%s] Post-merge respell skipped (%s)", job_id, _gr_e)
    except Exception as _e:
        logger.warning("[%s] Post-merge re-sanitize skipped (%s) — shipping the "
                       "merged track unfiltered", job_id, _e)
        return rows
    return out


async def _post_complete_gap_recovery(job_id: str, orchestrator) -> None:
    """Fill music-buried transcript holes AFTER the job completes.

    Slices only the uncovered spans, Demucs-separates them (CPU), re-ASRs the
    vocal stems, translates any recovered lines, and merges them ADDITIVELY
    into both tracks — existing cues are never touched. Runs in the deferred
    post-COMPLETE task (after SEO), so the reported analysis time is
    unchanged; the UI transcript refreshes in place when it lands."""
    from backend.services.vocal_gap_recovery import (
        merge_recovered, recover_gap_dialogue)

    if not bool(getattr(settings, "VOCAL_GAP_RECOVERY_ENABLED", True)):
        return
    job = await database.load_job(job_id)
    if job is None:
        return
    _src = [s.model_dump() if hasattr(s, "model_dump") else dict(s)
            for s in (getattr(job, "transcript", None) or [])]
    if len(_src) < 4:
        return
    _audio = os.path.join(database._job_dir(job_id), "audio.wav")
    source_lang = (getattr(job, "language", "") or "").strip().lower()
    recovered = await recover_gap_dialogue(
        job_id, _audio, _src, source_lang,
        os.path.join(database._job_dir(job_id), "gap_recovery"))
    if not recovered:
        return

    _merged_src, _added = merge_recovered(_src, recovered)
    if not _added:
        return
    # Voice attestation on the merged result: recovered cues are VAD-screened
    # by construction, but the merge is the last writer of the shipped
    # transcript — the same audio-truth gate the translate path applies.
    try:
        from backend.services.speech_coverage import attest_cues_to_voice
        _merged_src, _sv = attest_cues_to_voice(_merged_src, _audio)
        if _sv:
            logger.info(
                "[%s] Gap recovery: voice attestation dropped %d merged "
                "cue(s) with no voiced audio: %s",
                job_id, len(_sv), "; ".join(_sv[:6]))
    except Exception:
        pass
    updates: dict = {"transcript": _merged_src}

    # Translate the recovered lines when the job ships a translated track —
    # per-cue plain-text calls (the most robust local-model shape), with the
    # job's roster consolidations re-applied for name consistency.
    _tt = [s.model_dump() if hasattr(s, "model_dump") else dict(s)
           for s in (getattr(job, "translated_transcript", None) or [])]
    _added_tt = 0
    if _tt and orchestrator is not None:
        from backend.services.canonical_names import (
            apply_roster_corrections, roster_corrections_for_job)
        from backend.services.translator import SUPPORTED_LANGUAGES
        _tgt = (getattr(job, "subtitle_language", "") or "en").strip().lower() or "en"
        _tgt_name = SUPPORTED_LANGUAGES.get(_tgt, "English")
        translated_new: list[dict] = []
        _n_meta = 0
        for r in recovered:
            try:
                _out = await orchestrator.text_completion(
                    f"Translate this subtitle line to {_tgt_name}. "
                    f"Reply with ONLY the translation, no quotes.\n\n{r['text']}",
                    max_tokens=200, timeout=60, job_id=job_id,
                    skip_circuit_breaker=True, deterministic=True)
                # Full validation, not just non-empty: this surface shipped a
                # 12-cue refusal paragraph ("This sentence appears to be in
                # Japanese and seems to contain…") as subtitles because any
                # non-empty reply was merged verbatim. A recovered line whose
                # translation is unusable stays a hole — a hole reads better
                # than the model's commentary.
                _out = _validate_translation(
                    _out, source_lang, src_text=r.get("text"))
                if _out:
                    translated_new.append({**r, "text": _out})
                else:
                    _n_meta += 1
            except Exception:
                continue
        if _n_meta:
            logger.info(
                "[%s] Gap recovery: dropped %d recovered line(s) whose LLM "
                "translation was unusable (refusal/meta/echo)",
                job_id, _n_meta)
        if translated_new:
            _map = roster_corrections_for_job(job_id)
            if _map:
                _texts, _n = apply_roster_corrections(
                    [t["text"] for t in translated_new], _map)
                for t, txt in zip(translated_new, _texts):
                    t["text"] = txt
            _merged_tt, _added_tt = merge_recovered(_tt, translated_new)
            # The two tracks do NOT accept the same number of cues and never
            # will. merge_recovered dedups on a 0.7 similarity ratio; on the
            # source track both sides are Whisper Japanese and most recoveries
            # dedup away, while on the translated track the incumbents came
            # from one translator and the recoveries from another, so the same
            # line renders differently enough to score below the gate and land
            # twice. A measured run merged 21 into the source and 27 into the
            # shipped English, and reported "22" for both.
            if _added_tt:
                try:
                    from backend.services.speech_coverage import (
                        attest_cues_to_voice)
                    _merged_tt, _tv = attest_cues_to_voice(_merged_tt, _audio)
                    if _tv:
                        logger.info(
                            "[%s] Gap recovery: voice attestation dropped %d "
                            "translated cue(s) with no voiced audio: %s",
                            job_id, len(_tv), "; ".join(_tv[:6]))
                except Exception:
                    pass
                # The merged track is what ships. Put it through the same
                # cue-level cleanup the main path applies at persist — without
                # this the recovered cues reach the viewer screened only for
                # voiced audio.
                _pre_san = len(_merged_tt)
                _merged_tt = _resanitize_after_merge(
                    _merged_tt, _tgt, job_id)
                if len(_merged_tt) != _pre_san:
                    logger.info(
                        "[%s] Gap recovery: post-merge cleanup %d → %d cue(s)",
                        job_id, _pre_san, len(_merged_tt))
                # Condensation LAST, because the passes above change what
                # needs condensing: the fragment merge lengthens cues and the
                # run-on split re-cuts them. On a measured run the merge ran
                # 334 → 311 and the split 311 → 321 with no condensation
                # afterwards, and the shipped track's reading rate went the
                # wrong way — cps p90 25.0 against the reference's 19.1, with
                # sixteen cues over 30 cps where the reference has none.
                # Condensation at translate time cannot help; it ran nine
                # minutes before these cues existed in this shape.
                if bool(getattr(settings, "SUBTITLE_CONDENSE_OVER_CPS", True)):
                    try:
                        _merged_tt, _cd_n = await _condense_over_cps_cues(
                            _merged_tt, orchestrator, job_id=job_id,
                            model_override=_resolve_polish_model_override(
                                orchestrator))
                        if _cd_n:
                            logger.info(
                                "[%s] Gap recovery: condensed %d unreadably-"
                                "fast cue(s) after the merge", job_id, _cd_n)
                    except Exception as _cd_e:
                        logger.warning(
                            "[%s] Post-merge condensation skipped (%s)",
                            job_id, _cd_e)
                updates["translated_transcript"] = _merged_tt

    await database.update_job_status(job_id, **updates)
    # Report BOTH counts. The user reads the shipped subtitle file, so the
    # translated count is the honest headline; the source count is kept for
    # the log because a divergence between them is the signal that the dedup
    # gate is behaving differently on the two tracks.
    _shipped = _added_tt if _tt else _added
    logger.info(
        "[%s] Gap recovery merged %d cue(s) into the source track and %d into "
        "the translated track", job_id, _added, _added_tt)
    await broadcast_ws(job_id, {
        "type": "background_task", "task": "vocal_recovery",
        "status": "complete",
        "message": (f"Recovered {_shipped} line(s) from music-buried scenes"
                    " (vocal separation)"),
    })


async def _set_translation_status(job_id: str, status: str, reason: Optional[str] = None):
    """Persist a visible, job-level translation outcome + broadcast it (Task 3).

    ``status`` is ``"translated"`` or ``"translation_failed"``. A *planned*
    translation that does not produce target-language output must surface here
    so the job never silently presents as a clean COMPLETE with source-language
    subtitles. Best-effort: never raises into callers.
    """
    try:
        await database.update_job_status(
            job_id,
            translation_status=status,
            translation_error=(reason or None),
        )
    except Exception as _e:
        logger.debug("[%s] translation_status persist skipped: %s", job_id, _e)
    try:
        await broadcast_ws(job_id, {
            "type": "translation_status",
            "state": status,
            "status": status,
            "message": reason or (
                "Subtitles translated" if status == "translated"
                else "Translation did not run — keeping source-language subtitles"),
        })
    except Exception:
        pass


async def _run_post_clip_followups(job_id: str, orchestrator, pp_result: Optional[dict], clips,
                                   run_seo: bool = True):
    """Clip-dependent finishers that run AFTER clip extraction: rebuild clip
    captions from the translated transcript (when translation succeeded) and
    seed per-clip Auto-SEO from the best-available transcript.

    ``run_seo=False`` runs only the (cheap) caption refresh — the caller
    defers the Auto-SEO LLM calls to after the COMPLETE save via
    ``_auto_seo_followup`` so they stop blocking job completion.

    Split out of ``_background_post_processing`` so subtitle translation can run
    BEFORE clip extraction (and therefore never be skipped when the clip stage
    fails) while the parts that genuinely need clips still run once the clips
    exist. Best-effort throughout — a failure here never aborts the finalize.
    ``clips`` (the in-process list) is threaded as the fallback for both
    finishers because the DB round-trip can read back 0 clips before the
    COMPLETE save lands.
    """
    pp = pp_result or {}
    fallback_clips = list(clips or [])
    # The authoritative clip list to hand back for the COMPLETE save. Starts as
    # the in-process clips and is upgraded to the refreshed / SEO'd list as those
    # steps run, so the final save never depends on the DB reading back clips.
    final_clips = list(fallback_clips)
    target_name = pp.get("target_name") or "the target language"

    # (a) Re-derive clip caption / hook_text / title from the translated
    #     transcript so the Viral Clips cards show the target language.
    # ``seo_input_clips`` is what Auto-SEO (step b) runs on. It MUST be the
    # refreshed (target-language) list, not the original ``fallback_clips`` —
    # the DB reads back 0 clips here, so if SEO fell back to the stale source
    # list it would re-persist Japanese captions over the English refresh.
    seo_input_clips = fallback_clips
    if pp.get("translated") and pp.get("target_transcript"):
        try:
            _refreshed, _refreshed_clips = await _refresh_clips_with_translation(
                job_id, list(pp["target_transcript"]),
                fallback_clips=fallback_clips,
            )
            if _refreshed_clips:
                seo_input_clips = _refreshed_clips
                # Carry the English list forward even if SEO returns nothing,
                # so a skipped/failed SEO pass can't revert the COMPLETE save
                # to the source-language clips.
                final_clips = _refreshed_clips
            if _refreshed > 0:
                await broadcast_ws(job_id, {
                    "type": "clips_refreshed",
                    "message": f"Refreshed {_refreshed} clip captions in {target_name}",
                })
        except Exception as _cr_err:
            logger.warning("[%s] Post-translation clip refresh failed: %s", job_id, _cr_err)

    # (b) Seed per-clip SEO from the final transcript (translated when
    #     available, otherwise the polished source). Skipped when the caller
    #     defers SEO to after the COMPLETE save (_auto_seo_followup runs it).
    if run_seo:
        final_clips = await _auto_seo_followup(
            job_id, orchestrator, pp, seo_input_clips, final_clips)
    # Hand the final (target-language caption/hook/title + SEO) list back so the
    # caller can persist it directly — the DB round-trip can't be trusted to
    # have these clips during post-processing.
    return final_clips


async def _auto_seo_followup(job_id: str, orchestrator, pp: dict,
                             seo_input_clips, final_clips):
    """The Auto-SEO half of the post-clip followups: per-clip, per-platform
    LLM copy. Pure metadata on already-final clips — safe to run either
    inline (legacy) or AFTER the COMPLETE save (default: the calls no longer
    hold the job out of COMPLETE for minutes; the UI gets the copy via the
    existing background_task/clips_refreshed events). Returns the final clip
    list (SEO'd when it succeeded, the input list otherwise)."""
    seo_segments = pp.get("seo_transcript")
    if seo_segments is None:
        try:
            _j = await database.load_job(job_id)
            seo_segments = [
                s.model_dump() if hasattr(s, "model_dump") else s
                for s in (getattr(_j, "transcript", []) or [])
            ]
        except Exception:
            seo_segments = []
    try:
        await broadcast_ws(job_id, {
            "type": "background_task", "task": "auto_seo", "status": "running",
            "message": "Generating SEO titles, captions, and tags for clips...",
        })
        _seo_t0 = _time.monotonic()
        _g, _f, _seo_clips = await _auto_generate_clip_seo(
            job_id, list(seo_segments or []), orchestrator,
            fallback_clips=seo_input_clips,
            output_language=pp.get("output_lang", ""),
        )
        if _seo_clips:
            final_clips = _seo_clips
        _seo_mins = (_time.monotonic() - _seo_t0) / 60.0
        # Duration in the completion line: SEO runs AFTER the "Analyzed in
        # Xm Ys" banner freezes, so this is the only place the user learns
        # the enrichment's cost.
        await broadcast_ws(job_id, {
            "type": "background_task", "task": "auto_seo", "status": "complete",
            "message": (f"SEO generated for {_g} clips"
                        + (f" ({_f} failed)" if _f else "")
                        + (f" in {_seo_mins:.0f}m" if _seo_mins >= 1.0 else "")),
        })
    except Exception as _seo_err:
        logger.warning("[%s] Auto-SEO seeding failed: %s", job_id, _seo_err, exc_info=True)
        await broadcast_ws(job_id, {
            "type": "background_task", "task": "auto_seo", "status": "failed",
            "message": f"Auto-SEO skipped: {str(_seo_err)[:80]}",
        })
    return final_clips


async def _condense_over_cps_cues(
    translated: list, orchestrator, job_id: str = "",
    model_override: str | None = None,
) -> tuple[list, int]:
    """LLM-condense cues that remain unreadably fast AFTER the readability
    enforcer converged.

    The enforcer can split (needs word timings) and extend into idle time
    (needs idle time) — but a long cue jammed against its neighbor with
    neither ships at 30-100 chars/sec, a flash no viewer can read (run 44
    measured 10 such cues, worst 102 cps). Professional subtitlers CONDENSE
    that text to fit the window; this does the same with one batched,
    fail-soft LLM call. Guards: only cues over SUBTITLE_CONDENSE_CPS
    (default 28 — well past the 17-cps broadcast cap, so normal prose is
    never touched); a returned line is used only when it actually shrank and
    is non-empty; anything else keeps the original. Returns
    ``(translated, cues_condensed)``."""
    try:
        threshold = float(getattr(settings, "SUBTITLE_CONDENSE_CPS", 28.0) or 28.0)
        # The TARGET this pass writes to, deliberately not SUBTITLE_MAX_CPS.
        # That setting is 20.0 and is read by the fragment merge for its own
        # reasons; borrowing it here put every rewrite in the 17-20 band, and
        # the over-17 count then held at 97 for every threshold from 28 down
        # to 19 — the pass could not move its own metric no matter how many
        # cues it touched. The broadcast cap is 17 and that is what a
        # condensed line has to fit.
        max_cps = float(getattr(settings, "SUBTITLE_CONDENSE_TARGET_CPS", 17.0)
                        or 17.0)

        def _get(seg, key, default=None):
            if isinstance(seg, dict):
                return seg.get(key, default)
            return getattr(seg, key, default)

        offenders: list = []  # (index, text, budget_chars)
        for i, seg in enumerate(translated or []):
            txt = str(_get(seg, "text", "") or "").strip()
            if not txt or txt.startswith("["):
                continue  # markers stay verbatim
            try:
                dur = float(_get(seg, "end", 0) or 0) - float(_get(seg, "start", 0) or 0)
            except (TypeError, ValueError):
                continue
            if dur <= 0:
                continue
            if len(txt) / dur > threshold:
                budget = max(20, int(dur * max_cps))
                if budget < len(txt):
                    offenders.append((i, txt, budget))
        if not offenders or orchestrator is None:
            return translated, 0
        logger.info(
            "[%s] %d cue(s) still over %.0f cps after readability enforcement "
            "— condensing to fit their display windows",
            job_id or "-", len(offenders), threshold)

        numbered = "\n".join(
            f"{n + 1}. (max {b} chars) {t}"
            for n, (_i, t, b) in enumerate(offenders))
        prompt = (
            "These subtitle lines display too briefly for a viewer to read "
            "them at their current length. Rewrite EACH line within its "
            "character budget while preserving its meaning, tone and any "
            "names. "
            # Register, repeated here on purpose. This pass rewrites the
            # LONGEST cues, which are exactly the over-formal ones the
            # translation prompt's register rule targets — and with no register
            # guidance of its own it will happily trade a spoken verb for a
            # shorter written-register synonym, undoing that work on the cues
            # where it is most visible.
            "Write plain spoken dialogue: prefer the short common word over the "
            "formal or latinate one, keep contractions and forms of address "
            "(sir, Lieutenant, Colonel), and never swap a spoken verb for a "
            "written-register synonym just to save characters. "
            "Cut filler and redundancy, never the substance. "
            f"Return ONLY a JSON array of exactly {len(offenders)} strings, "
            "in order.\n\n"
            f"Lines:\n{numbered}"
        )
        _schema = {"type": "array", "items": {"type": "string"},
                   "minItems": len(offenders), "maxItems": len(offenders)}
        kwargs: dict = {
            "max_tokens": min(2048, 100 + 40 * len(offenders)),
            "timeout": 60.0,
            "job_id": job_id or "",
            "skip_circuit_breaker": True,
            "json_schema": _schema,
        }
        if model_override:
            kwargs["model_override"] = str(model_override).strip()
        try:
            raw = await asyncio.wait_for(
                orchestrator.text_completion(prompt, **kwargs), 75.0)
        except TypeError:
            raw = await asyncio.wait_for(
                orchestrator.text_completion(prompt), 75.0)
        try:
            import json as _json
            s = (raw or "").strip()
            s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s)
            arr = _json.loads(s[s.index("["):s.rindex("]") + 1])
        except Exception:
            return translated, 0
        if not isinstance(arr, list) or len(arr) != len(offenders):
            return translated, 0

        changed = 0
        changed_over = 0
        for (i, orig, _budget), new in zip(offenders, arr):
            new_txt = str(new or "").strip()
            if not new_txt or len(new_txt) >= len(orig):
                continue  # must actually shrink; else keep the original
            # ``_budget`` was computed per cue and then never consulted, so a
            # rewrite that shed one character counted as a success. Consult it
            # now — but only to COUNT, never to cut. Trimming an over-long
            # rewrite at a word boundary was tried and rejected: it turns
            # "The narration, condensed." into "The narration", which is not a
            # condensation but a fragment, and a slightly-fast readable line
            # beats broken English on screen every time. A rewrite that
            # shrank is kept; one that missed its budget is reported.
            if len(new_txt) > _budget:
                changed_over += 1
            seg = translated[i]
            if isinstance(seg, dict):
                seg["text"] = new_txt
            else:
                seg.text = new_txt
            changed += 1
        if changed_over:
            # Under-delivery must be visible. A silent partial result reads as
            # a working pass and is how the reading-rate metric stayed flat
            # across three runs while the log said cues had been condensed.
            logger.info(
                "[%s] Condensation: %d of %d rewritten cue(s) still exceed "
                "their display budget", job_id or "-", changed_over, changed)
        return translated, changed
    except Exception as _cd_err:
        logger.debug("[%s] over-cps condensation skipped: %s", job_id or "-", _cd_err)
        return translated, 0


async def _background_post_processing(
    job_id: str, transcript: list, orchestrator, job,
    polished_already: bool = False,
):
    """Run subtitle translation + target-language polish (and, when no
    translation is needed or translation fails, the source-language polish
    fallback). Returns an outcome ``dict`` (see ``_result`` below) — it does
    NOT touch clips.

    Awaited on the critical path from ``_run_analysis_inner`` BEFORE clip
    extraction (Task 1), so a clip-stage failure (Replicate 429, etc.) can never
    bypass translation. The clip-dependent finishers (caption refresh + Auto-SEO)
    were split out into ``_run_post_clip_followups``, which the caller runs after
    the clip stage using the returned outcome.

    Reordered to translate-THEN-polish: the reframer's Whisper path runs
    task="transcribe" (source-language output), so the LLM translator is what
    actually produces the target language. The sequence is (a) translate →
    (b) LLM polish on the translated text (lang=target) → (c) sentence
    resegment + readability reflow in the target language → (d) final dedup →
    persist ``translated_transcript`` (no status pin — the job is not terminal
    yet; the COMPLETE save happens in the caller after clips). When no
    translation is needed, the source-language polish runs here only if it
    wasn't already done on the critical path. On any failure the best available
    transcript is kept and a visible ``translation_failed`` status is set — we
    never persist the raw source while labelling it translated, and never ship
    a raw, unpolished transcript.

    Returns ``_result`` with keys: ``will_translate``, ``translated``,
    ``source_transcript`` (for the caller's ``transcript`` field — polished on
    the fallback paths), ``target_transcript`` (translated+polished, for clip
    refresh), ``seo_transcript`` (what Auto-SEO should read), ``target_name``
    and ``failed_reason``.
    """
    logger.info("[%s] _background_post_processing entry (polished_already=%s)",
                job_id, polished_already)

    def _as_dicts(items):
        return [
            t.model_dump() if hasattr(t, "model_dump") else dict(t)
            for t in (items or [])
        ]

    # Outcome contract returned to ``_run_analysis_inner`` so it can (a) adopt
    # the finalized SOURCE transcript for the COMPLETE save (polished on the
    # no-translation / translation-failed paths — never raw), (b) drive the
    # post-clip caption refresh + Auto-SEO from the right transcript, and
    # (c) fail loud when a planned translation produced no output (Task 3).
    _result = {
        "will_translate": False,
        "translated": False,
        "source_transcript": None,   # SOURCE transcript for the `transcript` field
        "target_transcript": None,   # translated+polished transcript (clip refresh)
        "seo_transcript": None,      # transcript Auto-SEO should read from
        "target_name": "",
        "failed_reason": None,
    }

    # ── Resolve source / target languages (used by every branch below) ──
    # An explicit job.subtitle_language always wins; otherwise auto-translate
    # non-English audio to English so the default UX matches expectations
    # (upload Japanese → get English subtitles).
    from backend.services.compat_stubs import _last_detected_language
    from backend.services.language_codes import normalize_lang_code
    target_lang = normalize_lang_code(job.subtitle_language or "")
    source_lang = normalize_lang_code(job.language or "")
    if source_lang in ("", "auto"):
        # "auto" must resolve to the language Whisper actually detected — otherwise
        # the LLM gets a vague "translate from the source language" prompt and the
        # CJK purity check can't run, which is how half-Japanese tracks slipped
        # through.
        source_lang = normalize_lang_code(_last_detected_language.get("lang", "") or "")
    if not target_lang and source_lang and source_lang not in ("en", "english"):
        target_lang = "en"
        logger.info(
            "[%s] Auto-translating subtitles: %s → en (no explicit subtitle_language set)",
            job_id, source_lang,
        )
    logger.info(
        "[%s] subtitle_language=%s → target=%s, source=%s",
        job_id, job.subtitle_language or "(none)", target_lang or "(none)",
        source_lang or "auto",
    )
    _will_translate = bool(target_lang and target_lang != source_lang and transcript)
    _result["will_translate"] = _will_translate
    # The language the SHIPPED subtitles/clips end up in: the target when we
    # translate, else the source. The summary + Auto-SEO are written in THIS
    # language so everything (transcript, clips, summary, SEO) matches.
    _result["output_lang"] = (target_lang if _will_translate else source_lang) or ""

    # ── Transcript polishing — SOURCE language, fallback only ──
    # Runs only when NO translation was applied (when a translation follows,
    # the heavy polish runs on the TRANSLATED text instead) and only when the
    # critical-path polish was skipped (``polished_already`` is False). Defined
    # as a nested helper so BOTH the no-translation path and the
    # translation-failed fall-through can reuse it — the latter matters because
    # a translate-then-polish job skips the source polish on the critical path,
    # so if translation fails we still want the source transcript polished.
    async def _polish_source_if_needed():
        nonlocal transcript
        if polished_already or not settings.AI_TRANSCRIPT_CORRECTION or not transcript:
            return
        try:
            logger.info("[%s] Source-language transcript polish (fallback path, lang=%s)",
                        job_id, source_lang or "auto")
            await broadcast_ws(job_id, {
                "type": "background_task", "task": "transcript_polishing",
                "status": "running",
                "message": "Polishing transcript in background...",
            })
            # Polish in the SOURCE language — no Whisper-translate shortcut to
            # assume around (the reframer always transcribes, never translates).
            polished_models, best_report = await _polish_transcript_loop(
                job_id, transcript, orchestrator, source_lang,
                model_override=_resolve_polish_model_override(orchestrator),
            )
            polished_dicts = [
                p.model_dump() if hasattr(p, "model_dump") else dict(p)
                for p in polished_models
            ]
            if best_report is not None:
                await database.update_job_status(
                    job_id, transcript=polished_dicts, transcript_readability=best_report,
                )
            else:
                await database.update_job_status(job_id, transcript=polished_dicts)
            transcript = polished_models
            await broadcast_ws(job_id, {
                "type": "background_task", "task": "transcript_polishing",
                "status": "complete", "message": "Transcript polished",
            })
        except Exception as e:
            logger.warning("[%s] Background transcript polishing failed: %s",
                           job_id, e, exc_info=True)
            await broadcast_ws(job_id, {
                "type": "background_task", "task": "transcript_polishing",
                "status": "failed", "message": f"Polishing skipped: {str(e)[:80]}",
            })

    async def _dedup_source_transcript():
        """Guaranteed dedup + timing cleanup on the SOURCE transcript (Task 5).

        The translated path runs its own dedup before persisting; this mirror
        runs whenever translation was skipped OR failed, so the shipped
        transcript never carries duplicate / overlapping cues (the
        ``[6:23]``/``[6:23]`` and scattered-loop cases) just because the
        post-translation cleanup didn't get to run. Persists the cleaned
        ``transcript`` field. Best-effort: never raises into the caller.
        """
        nonlocal transcript
        if not transcript:
            return
        try:
            from backend.services.transcript_dedup import (
                collapse_adjacent_duplicates, drop_repetition_loops,
                collapse_overlapping_duplicates, collapse_intra_cue_repetition,
            )
            _src = [
                t.model_dump() if hasattr(t, "model_dump") else dict(t)
                for t in transcript
            ]
            _pre = len(_src)
            _ic = 0
            if getattr(settings, "SUBTITLE_INTRA_CUE_DEDUP_ENABLED", True):
                _src, _ic = collapse_intra_cue_repetition(
                    _src,
                    min_word_run=int(getattr(settings, "SUBTITLE_INTRA_CUE_MIN_WORD_RUN", 4)),
                )
            _src, _a = collapse_adjacent_duplicates(_src)
            _src, _o = collapse_overlapping_duplicates(_src)
            _src, _l = drop_repetition_loops(_src)
            if _a or _o or _l or _ic:
                logger.info(
                    "[%s] Source transcript dedup (translation %s): %d → %d "
                    "(%d adjacent, %d overlapping, %d repetition-loop, %d intra-cue)",
                    job_id, "skipped/failed", _pre, len(_src), _a, _o, _l, _ic,
                )
                transcript = _src
                await database.update_job_status(job_id, transcript=_src)
            else:
                logger.debug("[%s] Source transcript dedup: nothing to remove", job_id)
        except Exception as _dd_err:
            logger.warning("[%s] Source transcript dedup skipped (%s)", job_id, _dd_err)

    # ── Subtitle translation, then polish in the target language ──
    if _will_translate:
        from backend.services.translator import (
            SUPPORTED_LANGUAGES,
            TranslationFailedError, TranslationRateLimitedError,
        )
        target_name = SUPPORTED_LANGUAGES.get(target_lang, target_lang)
        source_name = SUPPORTED_LANGUAGES.get(source_lang, source_lang) if source_lang else "auto-detected"
        _result["target_name"] = target_name

        # ── Translation stage checkpoint (RESUME) ──
        # Keyed on the EXACT source cues being translated (hash of timing +
        # text) plus languages and the configured translation models — so an
        # edited transcript, a different Whisper model, or a model switch all
        # re-translate, while a crash after translation (mid-clips / mid-
        # export) resumes without re-paying the LLM pass.
        _tr_signature = {
            "src_hash": stage_checkpoints.transcript_hash(transcript),
            "audio_options": (f"v2:tokens={settings.WHISPER_BATCHED_TIMESTAMPS};"
                              f"reuse={settings.PIPELINE_REUSE_JOB_AUDIO};"
                              f"normalizer={settings.WHISPER_PRECONDITION_NORMALIZER}"),
            "source_lang": source_lang or "auto",
            "target_lang": target_lang,
            "models": (
                f"ollama={getattr(settings, 'OLLAMA_TRANSLATION_MODEL', '')};"
                f"openrouter={getattr(settings, 'OPENROUTER_TRANSLATION_MODEL', '')};"
                f"polish_tm={getattr(settings, 'SUBTITLE_POLISH_USES_TRANSLATION_MODEL', True)}"
            ),
        }
        _tr_ckpt = await stage_checkpoints.load_stage_checkpoint(
            job_id, "translation", signature=_tr_signature)
        if _tr_ckpt and _tr_ckpt.get("segments"):
            _restored = _tr_ckpt["segments"]
            logger.info(
                "[%s] RESUME: restored translated transcript from stage "
                "checkpoint (%d segments) — skipping translate + polish",
                job_id, len(_restored))
            _record_pipeline_warning(
                job_id,
                "Resumed translation from a saved checkpoint — reused the "
                "previous run's translated subtitles.")
            _upd = {"translated_transcript": _restored}
            if _tr_ckpt.get("readability") is not None:
                _upd["transcript_readability"] = _tr_ckpt["readability"]
            await database.update_job_status(job_id, **_upd)
            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "subtitle_translation",
                "status": "complete",
                "message": (f"Subtitles restored from checkpoint "
                            f"({len(_restored)} segments)"),
            })
            await _set_translation_status(job_id, "translated", None)
            _result.update(
                translated=True,
                source_transcript=_as_dicts(transcript),
                target_transcript=_restored,
                seo_transcript=_restored,
            )
            return _result

        logger.info("[%s] Subtitle translation: %s → %s (%d segments)",
                    job_id, source_name, target_name, len(transcript))
        # ── Cross-video contamination trace ──────────────────────────────────
        # Log a sample of the SOURCE cues actually being translated for THIS job,
        # so a "transcript belongs to a different video" report can be pinned to
        # the exact stage: if these source lines already match the wrong video,
        # the leak is upstream (audio/Whisper); if they're correct here but the
        # stored/translated track is wrong, it's downstream. Cheap + safe.
        try:
            def _txt(_c):
                return (_c.get("text") if isinstance(_c, dict) else getattr(_c, "text", "")) or ""
            _src_sample = " | ".join(_txt(c)[:50] for c in (transcript or [])[:4])
            logger.info("[%s] XLATE-TRACE source[ja] sample (n=%d): %s",
                        job_id, len(transcript or []), _src_sample)
        except Exception:
            pass

        # Per-video glossary (Key Name and Phrases) — loaded from disk so
        # the user can drop a JSON file in via the Settings UI without
        # restarting the pipeline.
        glossary = None
        if getattr(settings, "TRANSLATION_GLOSSARY_ENABLED", True):
            try:
                glossary = _load_job_glossary(job_id)
                if glossary:
                    logger.info(
                        "[%s] Loaded glossary with %d terms for translation",
                        job_id, len(glossary),
                    )
            except Exception as _g_err:
                logger.warning("[%s] Glossary load failed (%s) — translating without glossary",
                               job_id, _g_err)

        await broadcast_ws(job_id, {
            "type": "background_task",
            "task": "subtitle_translation",
            "status": "running",
            "message": f"Translating subtitles to {target_name}...",
        })

        # Scale timeout generously with segment count. Offline NMT is LOCAL and
        # FREE, so there's no cost reason to cap it tightly — a timeout here would
        # discard the whole translation and revert the user to source-language
        # subtitles, which we never want. 8 s/segment with a 30-min floor is
        # ~16x the measured NLLB rate even with the per-cue completeness retries,
        # so a real video never times out mid-translation. (The one-time offline
        # model download, when needed, also fits inside this floor.)
        _trans_timeout = max(1800, len(transcript) * 8)
        # Translator calls ``seg.text`` directly, so make sure every
        # row is a TranscriptSegment regardless of upstream shape.
        from backend.models import TranscriptSegment as _TS_for_translate
        from backend.services.audio_analyzer import is_subtitle_marker as _is_marker
        _trans_input = []
        _music_markers = []   # non-speech cues kept verbatim, re-merged after
        for t in (transcript or []):
            _txt = t.get("text", "") if isinstance(t, dict) else getattr(t, "text", "")
            if _is_marker(_txt):
                # Language-neutral marker ("[♪ music ♪]") — don't translate it.
                _music_markers.append(t if isinstance(t, dict) else (
                    t.model_dump() if hasattr(t, "model_dump") else dict(t)))
                continue
            if isinstance(t, _TS_for_translate):
                _trans_input.append(t)
            elif isinstance(t, dict):
                try:
                    _trans_input.append(_TS_for_translate(**t))
                except Exception:
                    pass
        # ── (a0-pre) Strip Whisper repetition-loop hallucinations from the SOURCE
        # BEFORE translating. On music / quiet / repetitive audio Whisper loops and
        # re-emits the same line at many scattered timestamps. The LLM/NMT paths
        # translate each copy 1:1, so the loop reappeared in the TRANSLATED
        # transcript (the "duplicated transcript" report) — and the translated-side
        # loop-drop was gated to the Whisper-native path, so it survived. Dropping
        # it here fixes the duplication at the ROOT for every engine and shrinks the
        # translate workload. ``_music_markers`` were already held out, so a real
        # ``[♪ music ♪]`` is untouched; genuine short interjections are CAPPED (to
        # 3), not erased, by the dropper.
        _refrains = set()
        if _trans_input:
            try:
                from backend.services.transcript_dedup import (
                    recurring_dialogue_starts,
                    collapse_adjacent_duplicates as _cad,
                    collapse_overlapping_duplicates as _cod,
                    drop_repetition_loops as _drl,
                    drop_scattered_duplicates as _dsd,
                    collapse_repeated_runs as _crr,
                    drop_repeated_sentences as _drs_src,
                    drop_misplaced_outro_stubs as _dos_src,
                )
                _pre_src_dd = len(_trans_input)
                # Block-level first (on the raw sequence): drop a whole run of
                # cues re-transcribed at later timestamps (Whisper double-pass).
                _trans_input, _sr = _crr(_trans_input)
                _trans_input, _sa = _cad(_trans_input)
                _trans_input, _so = _cod(_trans_input)
                _refrains = recurring_dialogue_starts(_trans_input)
                _trans_input, _ss = _dsd(_trans_input, protected_starts=_refrains)
                _trans_input, _sl = _drl(_trans_input, protected_starts=_refrains)
                # Sentence-level near-dups MUST die on the source side: once
                # each copy is translated independently, the wording diverges
                # and the translated-side dedup can no longer match them
                # (observed: the same surveillance-satellite line shipped
                # twice as two different English sentences). CJK sentences
                # compare by character similarity inside the dropper. The
                # window is WIDE here: Whisper's block re-decodes land 60-120s
                # after the original (run 45 shipped the 5:45 capsule scene
                # again at 7:24, 99 s later, with different cue boundaries
                # that defeat the run-level collapse); sung cues are exempt
                # inside the dropper so a repeating chorus survives.
                _trans_input, _sn = _drs_src(_trans_input, window_s=120.0, protected_starts=_refrains)
                # Whisper hallucinates outro formula words (次回 / 予告 /
                # "Preview") over the mid-episode eyecatch sting — drop them
                # before they get translated; the real end-of-episode preview
                # is inside the protected tail and survives.
                _trans_input, _sm = _dos_src(_trans_input)
                if _sa or _so or _sl or _ss or _sr or _sn or _sm:
                    logger.info(
                        "[%s] Source dedup before translate: %d → %d cue(s) "
                        "(%d run, %d adjacent, %d overlapping, %d repetition-loop, "
                        "%d scattered, %d sentence, %d outro-stub)",
                        job_id, _pre_src_dd, len(_trans_input), _sr, _sa, _so,
                        _sl, _ss, _sn, _sm)
            except Exception as _sdd_err:
                logger.warning("[%s] Pre-translate source dedup skipped (%s)",
                               job_id, _sdd_err)
        # ── (a-relisten) Second listen over the spans the first pass dropped ──
        # Whisper's VAD silently discards ordinary dialogue: measured against a
        # reference track for the same episode, 30 of its 347 cues had no
        # ClipAI counterpart at all — 985 characters, which was 93 % of the
        # whole content deficit. The Demucs-based recovery pass exists for
        # exactly this but runs post-COMPLETE, so its lines land after the
        # subtitle file has already been written and the user downloads a track
        # that is missing them. This is the cheap tier of that same pass: no
        # separation, one more Whisper call over the selected spans only. It
        # runs HERE, before resegmentation and translation, so recovered lines
        # are resegmented, translated, timed and formatted with everything else
        # rather than being spliced into a finished track. Separation-grade
        # recovery still follows post-COMPLETE for what a second listen can't
        # crack (dialogue genuinely buried under crowd noise or a music bed).
        if (_trans_input
                and bool(getattr(settings, "VOCAL_GAP_RELISTEN_INLINE", True))):
            try:
                from backend.models import TranscriptSegment as _TSrl
                from backend.services.vocal_gap_recovery import (
                    merge_recovered, recover_gap_dialogue)
                _rl_audio = os.path.join(database._job_dir(job_id), "audio.wav")
                if os.path.isfile(_rl_audio):
                    _rl_rows = [s.model_dump() if hasattr(s, "model_dump") else dict(s)
                                for s in _trans_input]
                    _rl_new = await recover_gap_dialogue(
                        job_id, _rl_audio, _rl_rows, source_lang,
                        os.path.join(database._job_dir(job_id), "gap_relisten"),
                        separate=False)
                    if _rl_new:
                        _rl_merged, _rl_added = merge_recovered(_rl_rows, _rl_new)
                        if _rl_added:
                            _trans_input = [
                                _TSrl(**r) if isinstance(r, dict) else r
                                for r in _rl_merged]
                            logger.info(
                                "[%s] Second listen recovered %d dialogue cue(s) the "
                                "first pass dropped — merged BEFORE translation so "
                                "they ship in the subtitle file",
                                job_id, _rl_added)
            except Exception as _rl_e:
                logger.warning("[%s] Second-listen recovery skipped (%s)", job_id, _rl_e)

        # ── (a-quiet) Boosted re-decode of quiet low-confidence cues ──
        # The relisten above recovers dialogue Whisper DROPPED; this pass
        # repairs dialogue Whisper KEPT but guessed at — whispered/off-mic
        # lines whose avg_logprob is deep underwater. Each suspect's window
        # is re-decoded from a loudness-normalized slice and the text swaps
        # in place only on a clear confidence win, BEFORE translation, so a
        # bad guess never reaches the subtitle file. Timing never changes.
        if (_trans_input
                and bool(getattr(settings, "WHISPER_QUIET_REDECODE", True))):
            try:
                from backend.models import TranscriptSegment as _TSqr
                from backend.services.vocal_gap_recovery import (
                    redecode_quiet_segments)
                _qr_audio = os.path.join(database._job_dir(job_id), "audio.wav")
                if os.path.isfile(_qr_audio):
                    _qr_rows = [s.model_dump() if hasattr(s, "model_dump") else dict(s)
                                for s in _trans_input]
                    _qr_n = await redecode_quiet_segments(
                        job_id, _qr_audio, _qr_rows, source_lang,
                        os.path.join(database._job_dir(job_id), "quiet_redecode"))
                    # Rebuild even on 0 replacements: confidence-confirmed
                    # cues carry lifted avg_logprob values that downstream
                    # [UNRELIABLE ASR] marking must see.
                    if any(r.get("quiet_redecoded") for r in _qr_rows):
                        for r in _qr_rows:
                            r.pop("quiet_redecoded", None)
                        _trans_input = [
                            _TSqr(**r) if isinstance(r, dict) else r
                            for r in _qr_rows]
                        if _qr_n:
                            logger.info(
                                "[%s] Quiet redecode repaired %d low-confidence "
                                "cue(s) before translation", job_id, _qr_n)
            except Exception as _qr_e:
                logger.warning("[%s] Quiet redecode skipped (%s)", job_id, _qr_e)

        # ── (a0) Resegment the SOURCE into one-utterance-per-cue units before
        # translating (Task 5). NMT translates cleaner sentence units far more
        # reliably than run-on blocks, and it keeps source↔target cue counts
        # comparable. Markers were already held out into _music_markers, so this
        # only touches dialogue. The target side resegments again post-translate.
        if getattr(settings, "SENTENCE_SEGMENTATION_ENABLED", True) and _trans_input:
            try:
                from backend.services.sentence_segmenter import resegment_by_sentence
                _pre_src_seg = len(_trans_input)
                _trans_input = resegment_by_sentence(_trans_input)
                if len(_trans_input) != _pre_src_seg:
                    logger.info("[%s] Source resegmentation (pre-translate): %d → %d cues",
                                job_id, _pre_src_seg, len(_trans_input))
            except Exception as _src_seg_err:
                logger.warning("[%s] Source resegmentation skipped (%s)",
                               job_id, _src_seg_err)
        # ── (a-win) Degenerate-window sweep — the last net before translation.
        # No source cue may reach the translator with an unusable window: a
        # measured run let 20 through (stale stem-relative word rows re-timed
        # them) and the whole block shipped at 0:00 over the opening theme.
        # Echoes of validly-timed cues drop; unique text is re-timed between
        # its list neighbours.
        if _trans_input:
            try:
                from backend.services.transcript_sanitize import (
                    repair_degenerate_cue_windows)
                _trans_input, _dw_drop, _dw_fix = (
                    repair_degenerate_cue_windows(_trans_input))
                if _dw_drop or _dw_fix:
                    logger.warning(
                        "[%s] Degenerate-window sweep: dropped %d echo/unplaceable "
                        "cue(s), re-timed %d unique cue(s)%s%s",
                        job_id, len(_dw_drop), len(_dw_fix),
                        (" — " + "; ".join(_dw_drop[:8])) if _dw_drop else "",
                        (" — " + "; ".join(_dw_fix[:8])) if _dw_fix else "")
            except Exception as _dw_e:
                logger.debug("[%s] Degenerate-window sweep skipped (%s)",
                             job_id, _dw_e)
        # ── (a-pre) Pre-fetch the Whisper-EN timing reference CONCURRENTLY ──
        # The hybrid word-timing step (c-hybrid below) needs a Whisper-native
        # English pass as its timing reference. On Companion rigs that pass
        # runs remotely and decodes the FULL file regardless of windows — it
        # depends only on the SOURCE segments, not on the translation — yet
        # it classically ran AFTER the multi-minute LLM loop, adding its
        # whole runtime to the job tail (observed: 78 s serial at 21:15 on a
        # run whose LLM loop it could have hidden inside). Start it now: the
        # sidecar decode borrows a slice of the Companion GPU from the
        # translation batches for ~a minute and removes itself from the
        # critical path entirely. Local-decode rigs keep the classic
        # sequential windowed pass (windows need the translated cues).
        # Fail-soft in every direction: the getter never raises (it returns
        # [] → tier B, exactly like the classic remote call), and a pre-fetch
        # no branch consumes (whisper-native/NMT engine won) is cancelled.
        _ref_pretask = None
        try:
            from backend.services.reframer_audio import (
                remote_whisper_configured as _rwc_pf,
                remote_whisper_supports_translate as _rwst_pf)
            if (getattr(settings, "HYBRID_WORD_TIMING_ENABLED", True)
                    and getattr(settings, "TRANSLATION_PREFER_LLM", True)
                    and str(target_lang or "").lower().startswith("en")
                    and _trans_input
                    and _rwc_pf() and _rwst_pf()):
                _ref_pretask = asyncio.create_task(
                    _get_whisper_en_timing_reference(
                        getattr(job, "file_path", None), source_lang,
                        [s.model_dump() if hasattr(s, "model_dump") else dict(s)
                         for s in _trans_input],
                        job_id, translated_cues=None))
                logger.info(
                    "[%s] Hybrid timing: Whisper-EN reference PRE-FETCH "
                    "started on the Companion — decoding concurrently with "
                    "the translation below", job_id)
        except Exception as _pf_err:
            logger.debug("[%s] timing-reference pre-fetch skipped: %s",
                         job_id, _pf_err)
            _ref_pretask = None
        # AWAIT the pre-fetch before any text-model work. "Concurrently with
        # the translation below" was a false parallelism: the reference decode
        # and the text model share ONE remote card, and running them together
        # makes both slower — measured end-state on a real run: the canonical
        # -names call cold-loaded the 14B beside the running decode, the
        # sidecar release-wait then burned its full 240 s and gave up SEVEN
        # SECONDS before the decode finished, the 14B loaded onto the still-
        # occupied card, hit OOM, was reloaded with partial CPU offload for
        # the rest of the job, and after three 300-second stalls the circuit
        # breaker abandoned the provider entirely — the episode shipped
        # offline-NMT output 44 minutes late. Sequential is strictly faster
        # here. The wait is BOUNDED: past the cap, the sidecar is released
        # (killing the decode — timing degrades to tier B) so translation
        # always starts on a free card.
        if _ref_pretask is not None:
            _pf_cap = float(getattr(settings, "HYBRID_PREFETCH_AWAIT_S", 420.0))
            _pf_t0 = _time.monotonic()
            try:
                await asyncio.wait_for(asyncio.shield(_ref_pretask), timeout=_pf_cap)
                logger.info(
                    "[%s] Hybrid timing: reference decode finished in %.0fs — "
                    "the Companion card is free for the text model",
                    job_id, _time.monotonic() - _pf_t0)
            except asyncio.TimeoutError:
                logger.warning(
                    "[%s] Hybrid timing: reference decode still running after "
                    "%.0fs — releasing the sidecar (timing degrades to tier B) "
                    "so translation starts on a free card rather than beside a "
                    "busy one", job_id, _pf_cap)
                try:
                    from backend.services.reframer_audio import (
                        remote_whisper_release as _pf_rel)
                    await asyncio.to_thread(_pf_rel)
                except Exception:
                    pass
            except Exception as _pf_await_err:
                logger.debug("[%s] pre-fetch await failed (%s) — continuing",
                             job_id, _pf_await_err)
        try:
            # ── (a) Translate (LLM-first, then Whisper-native / offline NMT) ──
            logger.info("[%s] Translate START: %s → %s (%d segments)",
                        job_id, source_name, target_name, len(_trans_input))
            orchestrator.reset_circuit_breaker()

            # Surface the one-time offline-model auto-download to the UI over
            # the existing websocket channel.
            async def _nmt_status(msg: str):
                logger.info("[%s] %s", job_id, msg)
                # Push a REAL progress update (not just a background_task ping) so
                # the main bar + progress_message reflect translation progress —
                # otherwise it sat at a static 63 % "Translating…" for the whole
                # multi-minute pass and looked stuck. An optional "(a/b)" hint in
                # the message (per-batch cue counts) is mapped onto the 63→69 %
                # translation band so the bar actually advances; the changing
                # message also keeps the stuck-timer reset. ``except Exception``
                # only — a real cancel (CancelledError, a BaseException) still
                # propagates and stops the translation.
                _pct = translation_progress_pct(msg)
                try:
                    await _update_progress(
                        job_id, JobStatus.TRANSLATING, _pct, msg,
                        heartbeat_label="subtitle translation",
                        lane="translation")
                except Exception:
                    pass
                await broadcast_ws(job_id, {
                    "type": "background_task",
                    "task": "subtitle_translation",
                    "status": "running",
                    "message": msg,
                })

            # ── (a) Translate via the shared translation router ──
            # LLM-first when an editorial model is configured and
            # TRANSLATION_PREFER_LLM is on (the default) — it renders every cue
            # 1:1; then Whisper-native audio→English for →en (single-step, avoids
            # the transcribe-then-translate double-error); then offline NMT as
            # the fallback for other pairs or when the prior engines come back
            # empty / still source-language. The post-edit below polishes the
            # result. Whisper-native gets generous headroom (full ASR pass, may
            # run on CPU); the NMT path keeps the scaled timeout. See
            # translate_subtitles for the VRAM-release ordering on low-VRAM cards.
            translated, _engine_used = await translate_subtitles(
                _trans_input, source_lang, target_lang,
                video_path=getattr(job, "file_path", None),
                glossary=glossary,
                orchestrator=orchestrator,
                status_callback=_nmt_status,
                job_id=job_id,
                whisper_timeout=max(1800, _trans_timeout),
                nmt_timeout=_trans_timeout,
            )
            def _count_changed(_tr, _eng):
                if _eng == "whisper":
                    return len(_tr)
                # Compare against the coerced model list (``_trans_input``) so
                # the count works whether the caller handed us dicts or models.
                return sum(
                    1 for t, o in zip(_tr, _trans_input)
                    if (getattr(t, "text", "") or "") != (getattr(o, "text", "") or "")
                )

            _used_whisper_native = (_engine_used == "whisper")
            _used_llm = (_engine_used == "llm")
            changed = _count_changed(translated, _engine_used)
            if _used_whisper_native:
                logger.info("[%s] Whisper native translate: %d English cues "
                            "(offline, single-step, no LLM)", job_id, len(translated))

            logger.info("[%s] Translate DONE: %d/%d segments changed → %s",
                        job_id, changed, len(translated), target_lang)
            try:
                _out_sample = " | ".join(
                    ((getattr(t, "text", "") or "") if not isinstance(t, dict)
                     else (t.get("text") or ""))[:50]
                    for t in (translated or [])[:4])
                logger.info("[%s] XLATE-TRACE translated[%s] sample: %s",
                            job_id, target_lang, _out_sample)
            except Exception:
                pass
            # Never relabel the source as translated: if NOTHING changed the
            # translation effectively failed, so bail to the no-translation
            # path (keeps the source transcript + runs SEO on it) rather than
            # persisting Japanese under ``translated_transcript``.
            if changed == 0 and bool(getattr(
                    settings, "TRANSLATION_RETRY_AFTER_OUTAGE", True)):
                # One bounded retry when the provider answers again: a
                # 21-minute provider brown-out during the LLM loop shipped a
                # whole run source-language even though the same model
                # answered the summary call SECONDS after the give-up. A
                # cheap probe distinguishes "outage cleared" (retry
                # translates normally) from "provider still down" (fail as
                # before, no extra wait).
                _probe_ok = False
                try:
                    _probe = await orchestrator.text_completion(
                        "Reply with exactly: OK", max_tokens=8, timeout=45,
                        job_id=job_id, skip_circuit_breaker=True)
                    _probe_ok = bool((_probe or "").strip())
                except Exception:
                    _probe_ok = False
                if _probe_ok:
                    logger.warning(
                        "[%s] Translation produced 0 changed segments but the "
                        "text provider answers again — retrying the translate "
                        "pass once (outage recovery)", job_id)
                    await _nmt_status(
                        "Provider recovered — retrying subtitle translation…")
                    translated, _engine_used = await translate_subtitles(
                        _trans_input, source_lang, target_lang,
                        video_path=getattr(job, "file_path", None),
                        glossary=glossary,
                        orchestrator=orchestrator,
                        status_callback=_nmt_status,
                        job_id=job_id,
                        whisper_timeout=max(1800, _trans_timeout),
                        nmt_timeout=_trans_timeout,
                    )
                    _used_whisper_native = (_engine_used == "whisper")
                    _used_llm = (_engine_used == "llm")
                    changed = _count_changed(translated, _engine_used)
                    logger.info(
                        "[%s] Outage-recovery retry: %d/%d segments changed → %s",
                        job_id, changed, len(translated), target_lang)
            if changed == 0:
                raise RuntimeError(
                    "translation produced 0 changed segments — keeping source transcript")

            # ── (b-pre) Word-timed resegmentation for the Whisper-native path ──
            # Whisper-native emits a few long, multi-sentence cues but WITH word
            # timestamps. Split them into sentence cues NOW, using that word
            # timing for accurate boundaries, BEFORE the MT post-edit rewrites the
            # text and discards the word timestamps (transcript_polisher clears
            # ``words`` whenever it changes the text). Without this, the post-edit
            # path always falls back to a char-length proportional split — cues
            # land seconds off the audio. (The NMT path is source-aligned 1:1, so
            # it must resegment AFTER its post-edit — step (c) below.)
            _pre_resegmented = False
            if _used_whisper_native and getattr(
                    settings, "SENTENCE_SEGMENTATION_ENABLED", True):
                try:
                    from backend.services.sentence_segmenter import resegment_by_sentence
                    _pre_rs = len(translated)
                    translated = resegment_by_sentence(translated)
                    # The word-timed split rebuilds cue text from the (pre-glossary)
                    # words, so re-apply the glossary to the freshly-split cues.
                    if glossary:
                        try:
                            from backend.services.nmt_translator import apply_glossary as _ag
                            for _t in translated:
                                _txt = getattr(_t, "text", "") or ""
                                _t.text = _ag(_txt, _txt, glossary)
                        except Exception:
                            pass
                    _pre_resegmented = True
                    logger.info(
                        "[%s] Whisper resegmentation (word-timed, pre-polish): %d → %d segments",
                        job_id, _pre_rs, len(translated))
                except Exception as _prs_err:
                    logger.warning(
                        "[%s] Whisper pre-polish resegmentation failed (%s)", job_id, _prs_err)

            # Snapshot the TRANSLATED-but-unpolished draft now — this is the raw
            # machine translation before the AI post-edit below rewrites it, so
            # the UI can offer it as the "raw" transcript download (more useful
            # than the source-language Whisper output on a translated job).
            try:
                _tr_raw_dicts = [
                    t.model_dump() if hasattr(t, "model_dump") else dict(t)
                    for t in (translated or [])
                ]
                if _tr_raw_dicts:
                    await database.update_job_status(
                        job_id, translated_raw_transcript=_tr_raw_dicts)
            except Exception as _trr_err:
                logger.debug(
                    "[%s] could not save translated-raw transcript: %s", job_id, _trr_err)

            # ── (b) AI post-edit on the TRANSLATED text (MT post-editing) ──
            # Offline NMT produced the base translation; the editorial LLM now
            # POLISHES that rough draft toward natural, professional subtitles —
            # closing the quality gap WITHOUT doing the translation itself. This
            # is ONE source-aligned pass (the readability reflow is steps (c)/(c-
            # cont) below), so the model can post-edit each draft line against
            # its ORIGINAL source line (the ground truth for meaning).
            from backend.services.transcript_polisher import correct_transcript as _mtpe
            # Source↔draft alignment holds only for the offline-NMT path (1:1);
            # Whisper-native emits its own cue count, so drop the source ref then.
            _src_texts = [getattr(s, "text", "") or "" for s in _trans_input]
            if _used_whisper_native or len(_src_texts) != len(translated):
                _src_texts = None
            # Respect the master AI-correction switch (the old polish loop gated
            # on it too); when off, keep the raw NMT draft.
            if not getattr(settings, "AI_TRANSCRIPT_CORRECTION", True):
                logger.info("[%s] AI post-edit skipped (AI_TRANSCRIPT_CORRECTION off) — "
                            "keeping NMT draft", job_id)
            elif _used_llm and not bool(getattr(
                    settings, "TRANSLATION_POLISH_LLM_OUTPUT", True)):
                # Legacy behavior (flag off): treat the LLM translation as final.
                logger.info("[%s] AI post-edit skipped — the LLM produced the "
                            "translation directly (TRANSLATION_POLISH_LLM_OUTPUT "
                            "off)", job_id)
            elif _used_llm and _llm_translation_model_is_large(orchestrator) \
                    and bool(getattr(settings, "TRANSLATION_SKIP_POSTEDIT_LARGE_MODEL", True)):
                # A LARGE model (12B+) translated the subtitles directly — its
                # output is already professional MTPE-grade prose (the measured
                # Gundam run: coherent, meaning-accurate English). A SECOND
                # large-model pass over it is redundant AND the single biggest
                # time sink: on the paired 4070 (9.5 GB budget) that pass spilled
                # to CPU and hit "all providers failed", burning ~13 min to polish
                # only 38/277 cues. Skip it — the deterministic nets (casing,
                # de-salad, glossary) already ran inside translate_via_llm. A
                # SMALL-model (4B) translation still gets the post-edit below,
                # where it genuinely fixes typos / word-salad.
                logger.info(
                    "[%s] AI post-edit skipped — a large model translated "
                    "directly; its output is already polished (skips a redundant "
                    "12B pass, ~13 min on the measured run)", job_id)
            elif _used_llm:
                # The 4B local translator's raw output IS the track viewers
                # read, and it ships typos ("bigdest", "Pantss") and word-salad
                # ("Hand kimchi") — the 21:32 run's polish only ever touched
                # the JAPANESE source. Run the translation-mode polish on the
                # ENGLISH track too. The historical revert-to-source failure
                # (an older post-edit comparing against the source) is fenced
                # twice: source_texts only attach when counts align 1:1, and
                # the fraction_untranslated guard below rejects any polish
                # that raises the source-script share.
                logger.info(
                    "[%s] AI post-edit START on LLM-translated text (lang=%s, "
                    "%d segments%s)",
                    job_id, target_lang, len(translated),
                    ", source-aligned" if _src_texts is not None else "")
                # Route the post-edit to the best registry host that actually
                # HAS the polish model (the Companion GPU when paired). The
                # observed run polished at ~21 s/batch and exhausted its 600 s
                # budget with 307/488 cues left raw — consistent with the
                # provider sitting on a failed-over/local host where the 4B
                # model spills to CPU — while the translate pass on the
                # Companion ran ~10× faster. Explicit + logged so the next
                # log names the serving host either way.
                try:
                    _pol_model = _resolve_polish_model_override(orchestrator)
                    _oll_prov = getattr(orchestrator, "_providers", {}).get("ollama")
                    if _pol_model and _oll_prov is not None and hasattr(_oll_prov, "_host"):
                        from backend.services import ollama_registry as _poreg
                        _ph = await _poreg.pick_host(required_model=_pol_model)
                        if _ph is not None:
                            if str(_ph.url) != str(_oll_prov._host):
                                logger.info(
                                    "[%s] AI post-edit host re-pinned: %s → %s "
                                    "(first healthy host with %s)",
                                    job_id, _oll_prov._host, _ph.url, _pol_model)
                                _oll_prov._host = _ph.url
                            else:
                                logger.info(
                                    "[%s] AI post-edit host: %s (has %s)",
                                    job_id, _ph.name or _ph.url, _pol_model)
                except Exception as _ph_err:
                    logger.debug("[%s] post-edit host pin skipped: %s",
                                 job_id, _ph_err)
                # Live progress: this pass is the longest silent block in the
                # whole XLATE stage (observed ~11 min with NOTHING in the
                # Processing Log between the two recovery lines) — surface
                # per-batch progress so it reads as work, not a hang.
                async def _polish_progress(pct: int):
                    try:
                        await _update_progress(
                            job_id, JobStatus.TRANSLATING, 68,
                            f"Polishing translated subtitles… ({int(pct)}%)",
                            heartbeat_label="subtitle translation",
                            lane="translation")
                    except Exception:
                        pass
                _pe_t0 = _time.monotonic()
                try:
                    _pol = await asyncio.wait_for(
                        _mtpe(
                            translated, orchestrator,
                            job_id=job_id, language=target_lang,
                            source_texts=_src_texts, source_language=source_lang,
                            mode="translation",
                            model_override=_resolve_polish_model_override(orchestrator),
                            progress_callback=_polish_progress,
                        ),
                        timeout=max(600, len(translated) * 8),
                    )
                    if _pol:
                        from backend.services.translator import fraction_untranslated
                        _before = fraction_untranslated(translated, target_lang)
                        _after = fraction_untranslated(_pol, target_lang)
                        if _after > _before + 0.02:
                            logger.warning(
                                "[%s] AI post-edit reintroduced source language "
                                "(%.0f%% → %.0f%% source-script) — keeping the "
                                "pre-edit translation", job_id,
                                100 * _before, 100 * _after)
                        else:
                            translated = _pol
                            logger.info(
                                "[%s] AI post-edit DONE on LLM-translated text "
                                "in %.0fs", job_id, _time.monotonic() - _pe_t0)
                    # The post-edit can reintroduce the same small-model
                    # artifacts the translator guards against (invented
                    # "Name:" labels, free-run continuations) — re-run the
                    # deterministic sanitizers while source alignment holds.
                    if _src_texts is not None and len(_src_texts) == len(translated):
                        try:
                            from backend.services.translator import (
                                clamp_runaway_translation as _clamp_rt,
                                strip_invented_speaker_labels as _strip_spk,
                            )
                            for _si, _seg in enumerate(translated):
                                _t0 = getattr(_seg, "text", "") or ""
                                _t1 = _clamp_rt(
                                    _strip_spk(_t0, _src_texts[_si]),
                                    _src_texts[_si])
                                if _t1 != _t0:
                                    _seg.text = _t1
                        except Exception as _san_err:
                            logger.debug("[%s] post-edit sanitize skipped: %s",
                                         job_id, _san_err)
                except asyncio.TimeoutError:
                    logger.warning(
                        "[%s] AI post-edit on LLM output timed out — keeping "
                        "the raw LLM translation", job_id)
                except Exception as _pe_err:
                    logger.warning(
                        "[%s] AI post-edit on LLM output failed (%s) — keeping "
                        "the raw LLM translation", job_id, _pe_err)
            elif (not _used_whisper_native
                  and bool(getattr(settings, "OFFLINE_TRANSLATION_MTPE_ENABLED", True))
                  and (getattr(settings, "OLLAMA_HOST", "") or "").strip()
                  and (getattr(settings, "OLLAMA_TRANSLATION_MODEL", "") or "").strip()):
                # The offline NMT path already ran a dedicated MTPE post-edit
                # (NLLB/Opus draft → OLLAMA_TRANSLATION_MODEL) inside
                # translate_segments_with_fallback; don't double-edit it here
                # with the orchestrator's (possibly different) editorial model.
                logger.info("[%s] AI post-edit skipped — offline NMT path already "
                            "MTPE-polished the draft (OLLAMA_TRANSLATION_MODEL)", job_id)
            elif (bool(getattr(settings, "TRANSLATION_PREFER_LLM", True))
                  and not _used_llm):
                # The LLM path was PREFERRED and still didn't produce this
                # track — the translator just spent its retries failing on
                # this exact provider. A 300-segment post-edit is the same
                # workload on the same dying model, and a measured run paid
                # for trying anyway: ten more minutes of degraded partial-
                # offload inference whose edits corrupted words mid-token
                # ("liv in g", "reach ed") — strictly worse than the raw NMT
                # draft it rewrote. Keep the draft.
                logger.info(
                    "[%s] AI post-edit skipped — the preferred LLM translation "
                    "path just failed on this provider, so a full post-edit "
                    "would repeat the failure; keeping the raw NMT draft",
                    job_id)
            else:
                logger.info(
                    "[%s] AI post-edit START on translated text (lang=%s, %d segments, "
                    "MT post-editing%s)",
                    job_id, target_lang, len(translated),
                    ", source-aligned" if _src_texts is not None else "",
                )
                try:
                    _pol = await asyncio.wait_for(
                        _mtpe(
                            translated, orchestrator,
                            job_id=job_id, language=target_lang,
                            source_texts=_src_texts, source_language=source_lang,
                            mode="translation",
                            model_override=_resolve_polish_model_override(orchestrator),
                        ),
                        timeout=max(600, len(translated) * 8),
                    )
                    if _pol:
                        # Safety: a post-edit must never REINTRODUCE the source
                        # language. If it raised the source-script fraction it
                        # corrupted the draft — keep the pre-edit translation.
                        from backend.services.translator import fraction_untranslated
                        _before = fraction_untranslated(translated, target_lang)
                        _after = fraction_untranslated(_pol, target_lang)
                        if _after > _before + 0.02:
                            logger.warning(
                                "[%s] AI post-edit reintroduced source language "
                                "(%.0f%% → %.0f%% source-script) — keeping the pre-edit "
                                "translation", job_id, 100 * _before, 100 * _after)
                        else:
                            translated = _pol
                    logger.info("[%s] AI post-edit DONE on translated text: %d segments",
                                job_id, len(translated))
                except Exception as _pol_err:
                    logger.warning("[%s] Post-translation AI post-edit failed (%s) — keeping NMT draft",
                                   job_id, _pol_err)

            # ── (c) Sentence resegmentation in the target language ──
            # Skipped for Whisper-native — already done word-timed in (b-pre),
            # before the post-edit dropped its word timestamps; re-running it on
            # the now-wordless cues would only re-merge/re-split them with the
            # inaccurate proportional fallback.
            #
            # Skipped for the LLM path too. translate_via_llm emits clean,
            # one-utterance-per-cue output that already inherits the SOURCE's
            # word-timed boundaries (the source was sentence-resegmented with
            # Whisper words before translation), but the translated cues carry
            # NO words of their own. resegment_by_sentence would MERGE the
            # same-speaker run into one block then re-split it — and with no
            # words to time the split it falls back to a GLOBAL char-proportional
            # cut across the whole merged span, erasing the real per-cue timing
            # and the silences between cues. That is the "scrambled timing" the
            # LLM track otherwise showed. Its 1:1 cues are final here; the
            # per-cue readability reflow + dedup below still run.
            # ── Window attestation (1:1 boundary) ── a translated cue's time
            # window is inherited from its source cue; nothing may lose it
            # between here and the formatter. A measured run manufactured 48
            # mistimed cues the formatter then packed at 0:00 over silence —
            # the voice gate killed the phantoms but the LINES died with
            # them. Restoring the source window keeps each line at its true
            # audio position instead. WARNING level on purpose: this firing
            # names the defective stage (corruption upstream of this point).
            try:
                from backend.services.subtitle_aligner import (
                    restore_translation_windows)
                _rw = restore_translation_windows(translated, _trans_input)
                if _rw["restored"]:
                    logger.warning(
                        "[%s] Translation window attestation restored %d "
                        "cue window(s) from the source track: %s",
                        job_id, _rw["restored"], "; ".join(_rw["samples"]))
                if _rw["source_degenerate"]:
                    logger.warning(
                        "[%s] Window attestation: %d SOURCE cue(s) carry an "
                        "unusable window (corruption upstream of translation)",
                        job_id, _rw["source_degenerate"])
            except Exception as _rw_e:
                logger.debug("[%s] Window attestation skipped (%s)", job_id, _rw_e)

            if _used_llm:
                logger.info(
                    "[%s] Translated resegmentation skipped — LLM cues are already "
                    "1:1 and inherit the source's word-timed boundaries", job_id)
            elif getattr(settings, "SENTENCE_SEGMENTATION_ENABLED", True) and not _pre_resegmented:
                try:
                    from backend.services.sentence_segmenter import resegment_by_sentence
                    _pre_seg = len(translated)
                    translated = resegment_by_sentence(
                        [t.model_dump() if hasattr(t, "model_dump") else dict(t) for t in translated]
                    )
                    logger.info("[%s] Translated resegmentation: %d → %d segments",
                                job_id, _pre_seg, len(translated))
                except Exception as _rs_err:
                    logger.warning("[%s] Translated resegmentation failed (%s)", job_id, _rs_err)
            # ── (c-hybrid) Timing refinement — EVERY translation path ──
            # Runs regardless of which engine produced the text: the LLM
            # path's cues carry no word timing at all, and the NMT/whisper-
            # native fallbacks previously shipped with ZERO refinement
            # because this block was gated on _used_llm — a fallback run got
            # no per-word highlight timing, no run-on splitting, and no CTC
            # start-tightening. Timing parity is enforced by this machinery,
            # not by the translator, so it must not depend on the translator.
            # ── (c-hybrid) Project audio-aligned word timings onto the LLM text ──
            # The LLM gives faithful English but NO timing. Get Whisper's
            # native English word timestamps as a TIMING REFERENCE (its text is
            # discarded) and project them onto the LLM cues via same-language
            # EN↔EN alignment (tier A); fall back to the 1:1 source cue's word
            # pauses (tier B); else keep the cue whole (tier C). Cues that gain
            # word timing can then be split at REAL audio pauses below.
            if getattr(settings, "HYBRID_WORD_TIMING_ENABLED", True):
                try:
                    from backend.services.subtitle_aligner import project_hybrid_timings
                    from backend.models import TranscriptSegment as _TSh
                    _llm_cues = [
                        t if isinstance(t, _TSh)
                        else _TSh(**(t.model_dump() if hasattr(t, "model_dump") else t))
                        for t in translated
                    ]
                    if _ref_pretask is not None:
                        # Started before the LLM loop — by now the decode
                        # normally finished minutes ago; awaiting is a
                        # no-op join, not a serial pass.
                        _whisper_ref = await _ref_pretask
                        _ref_pretask = None
                        logger.info(
                            "[%s] Hybrid timing: PRE-FETCHED Whisper-EN "
                            "reference consumed (%d cue(s)) — its decode "
                            "ran concurrently with translation", job_id,
                            len(_whisper_ref or []))
                    elif str(target_lang or "").lower().startswith("en"):
                        _whisper_ref = await _get_whisper_en_timing_reference(
                            getattr(job, "file_path", None), source_lang,
                            [s.model_dump() if hasattr(s, "model_dump") else dict(s)
                             for s in _trans_input] if _trans_input else None,
                            job_id, translated_cues=_llm_cues)
                    else:
                        # Non-English target: the Whisper →EN decode is a
                        # reference for ENGLISH text and buys nothing here.
                        # Tiers B/C below are language-neutral and still give
                        # every cue a word-timing skeleton.
                        _whisper_ref = None
                    _tiers = project_hybrid_timings(
                        _llm_cues, whisper_en_segments=_whisper_ref,
                        source_cues=list(_trans_input) if _trans_input else None,
                        margin_s=float(getattr(settings, "HYBRID_ALIGN_MARGIN_S", 2.0)),
                        min_anchor_ratio=float(getattr(settings, "HYBRID_MIN_ANCHOR_RATIO", 0.30)),
                    )
                    translated = _llm_cues
                    logger.info(
                        "[%s] Hybrid timing projected: tier A (Whisper-EN)=%d, "
                        "tier B=%d, tier C=%d of %d cue(s); %d B/C cue(s) placed "
                        "on the real Whisper-EN voiced timeline (audio-anchored, "
                        "not char-proportional)",
                        job_id, _tiers["tier_a"], _tiers["tier_b"],
                        _tiers["tier_c"], _tiers["total"],
                        _tiers.get("ref_anchored", 0))
                except Exception as _hy_err:
                    logger.warning(
                        "[%s] Hybrid word-timing projection failed (%s) — keeping "
                        "LLM cues whole", job_id, _hy_err)

                # ── Forced-align the ENGLISH cues against the audio ──
                # The tiers above give roughly half the cues real audio word
                # times; the rest are spread across the cue window by
                # character width. Those fabricated times cost three things
                # at once: per-word highlighting advances by text length
                # instead of speech, the readability splitter refuses to cut
                # a cue it has no real word time for (so over-long cues ship
                # whole), and the cue's own start cannot be tightened onto
                # its first voiced word — which is why a cue can appear
                # before the speech it captions.
                #
                # CTC forced alignment fixes all three at the source: it is
                # the one step that yields true per-word onsets for EVERY
                # cue. It runs on the translated (English) track, which the
                # torchaudio wav2vec2 backend supports directly, and is
                # fail-soft — no backend or no audio leaves timings as-is.
                #
                # ENGLISH TARGETS ONLY: the backend is WAV2VEC2_ASR_BASE_960H,
                # an English acoustic model, and its normalizer lets any
                # Latin-script text through — on a non-English target it would
                # "align" the words to a monotonic-by-construction garbage
                # path and then OVERWRITE exact 1:1 timings with it.
                try:
                    if not str(target_lang or "").lower().startswith("en"):
                        raise RuntimeError(
                            f"target '{target_lang}' is not English — "
                            "wav2vec2 EN alignment would corrupt timings")
                    from backend.services.forced_aligner import align_translated_cues
                    # Hand the aligner the DEMUXED wav, never the container.
                    # torchaudio can only open an mp4 through its ffmpeg
                    # backend, and the GPU image builds FFmpeg 7.1
                    # (libavutil.so.59) which torchaudio 2.5.1 does not know
                    # how to load — so the container decode raises, the pass
                    # returns zeroes, and the whole alignment silently does
                    # nothing on exactly the image this runs on. Every other
                    # audio consumer here demuxes first; this is the sibling
                    # wav the extraction stage already wrote (16 kHz mono),
                    # which also avoids materialising ~550 MB of float32 for
                    # a 24-minute stereo track.
                    _fa_video = getattr(job, "file_path", None) or ""
                    _fa_wav = os.path.join(
                        os.path.dirname(_fa_video) or ".", "audio.wav")
                    _fa_path = _fa_wav if os.path.isfile(_fa_wav) else _fa_video
                    if _fa_path and translated:
                        _fa = await asyncio.to_thread(
                            align_translated_cues, _fa_path, translated)
                        if _fa.get("cues_aligned"):
                            logger.info(
                                "[%s] Cue alignment: %d/%d cue(s) force-aligned "
                                "to the audio via %s — %d word(s), mean shift "
                                "%.0f ms, %d cue start(s) tightened onto their "
                                "first voiced word, %d end(s) extended to the "
                                "voiced extent (%.0f s)",
                                job_id, _fa["cues_aligned"], len(translated),
                                _fa.get("backend"), _fa["words_aligned"],
                                _fa.get("mean_shift_ms", 0.0),
                                _fa.get("starts_tightened", 0),
                                _fa.get("ends_extended", 0),
                                _fa.get("elapsed_s", 0.0))
                        elif _fa.get("enabled"):
                            logger.info(
                                "[%s] Cue alignment: backend %s ready but no cue "
                                "aligned — keeping projected word timings",
                                job_id, _fa.get("backend"))
                except Exception as _fa_err:
                    logger.info(
                        "[%s] Cue forced alignment skipped (%s) — keeping "
                        "projected word timings", job_id, _fa_err)

            # A pre-fetched timing reference no branch consumed (whisper-native
            # or NMT engine won, or the hybrid block errored before the join):
            # cancel it so it can't outlive the job.
            if _ref_pretask is not None:
                _ref_pretask.cancel()
                _ref_pretask = None

            # ── Drift repair: pin projected timing to the audio ──
            # Timing that came from a projection tier can slide, and the slide
            # is one-sided (a measured run: 20 cues >1s EARLY vs 1 late, in
            # four windows covering 12% of the runtime). Two independent
            # corrections, cheapest first: cues whose start sits in silence
            # are pulled onto the next voice onset (audio truth, from the map
            # already cached for the attestation gate), then any RUN of
            # un-anchored cues that escaped the bracket of the CTC-aligned
            # cues around it is re-timed inside that bracket.
            try:
                from backend.services.speech_coverage import (
                    snap_cues_to_voice_onsets)
                _snap_wav = os.path.join(database._job_dir(job_id), "audio.wav")
                if os.path.isfile(_snap_wav) and translated:
                    translated, _snapped = snap_cues_to_voice_onsets(
                        translated, _snap_wav)
                    if _snapped:
                        logger.info(
                            "[%s] Voice-onset snap: %d cue(s) starting in "
                            "silence pulled onto their speech: %s",
                            job_id, len(_snapped), "; ".join(_snapped[:6]))
            except Exception as _snap_e:
                logger.warning("[%s] Voice-onset snap skipped (%s)",
                               job_id, _snap_e)
            try:
                from backend.services.subtitle_aligner import (
                    enforce_anchor_brackets)
                _br = enforce_anchor_brackets(translated)
                if _br["cues"]:
                    logger.info(
                        "[%s] Anchor brackets: re-timed %d cue(s) in %d "
                        "drifted run(s) between audio-aligned neighbours: %s",
                        job_id, _br["cues"], _br["runs"],
                        "; ".join(_br["samples"]))
            except Exception as _br_e:
                logger.warning("[%s] Anchor-bracket repair skipped (%s)",
                               job_id, _br_e)

            # Window attestation, second application: the hybrid timing +
            # forced-alignment stages above are the last writers before the
            # formatter — re-attest so a window they collapsed is restored
            # (idempotent; a no-op when they behaved). Firing HERE and not at
            # the 1:1 boundary above pins the corruption to those stages.
            try:
                from backend.services.subtitle_aligner import (
                    restore_translation_windows)
                _rw2 = restore_translation_windows(translated, _trans_input)
                if _rw2["restored"]:
                    logger.warning(
                        "[%s] Window attestation (post-timing) restored %d "
                        "cue window(s) collapsed by the timing stages: %s",
                        job_id, _rw2["restored"], "; ".join(_rw2["samples"]))
            except Exception as _rw2_e:
                logger.debug("[%s] Post-timing window attestation skipped (%s)",
                             job_id, _rw2_e)

            # ── (c cont.) Re-enforce readability in the target language ──
            # Translation changes character length dramatically — a CJK →
            # English pass typically doubles the line count. Iterate the
            # readability enforcer until the score plateaus.
            if getattr(settings, "SUBTITLE_CPS_ENFORCEMENT", True):
                try:
                    from backend.services.subtitle_formatter import (
                        enforce_readability, compute_readability_report,
                    )
                    from backend.models import TranscriptSegment as _TSr
                    _enforce_kwargs = dict(
                        max_cps=float(getattr(settings, "SUBTITLE_MAX_CPS", 20.0)),
                        max_chars_per_line=int(getattr(settings, "SUBTITLE_MAX_CHARS_PER_LINE", 42)),
                        min_duration_ms=int(getattr(settings, "SUBTITLE_MIN_DURATION_MS", 833)),
                        max_duration_ms=int(getattr(settings, "SUBTITLE_MAX_DURATION_MS", 9000)),
                        smart_line_breaks=bool(getattr(settings, "SUBTITLE_SMART_LINE_BREAKS", True)),
                        # Splitting is enabled, but on the LLM path it's gated to
                        # cues that now carry PROJECTED word timings (tier A/B):
                        # word_timed_split_only refuses the char-proportional time
                        # cut that scrambled word-less cues, so tier-C cues stay
                        # WHOLE while word-timed cues split at real audio pauses.
                        # Whisper-native + NMT keep their existing behavior.
                        allow_split=True,
                        word_timed_split_only=_used_llm,
                    )
                    _cur = [
                        t if isinstance(t, _TSr)
                        else _TSr(**(t.model_dump() if hasattr(t, "model_dump") else t))
                        for t in translated
                    ]
                    best_translated = list(_cur)
                    best_score = -1.0
                    for _rd_iter in range(4):
                        _cur = enforce_readability(list(_cur), **_enforce_kwargs)
                        try:
                            _sc = float(compute_readability_report(list(_cur)).get("score", 0) or 0)
                        except Exception:
                            _sc = 0.0
                        if _sc > best_score + 0.5:
                            best_score = _sc
                            best_translated = list(_cur)
                        else:
                            # Plateau reached — additional passes would only
                            # shuffle the same violations around.
                            break
                    translated = best_translated
                except Exception as _rd_err:
                    logger.warning("[%s] Post-translation readability enforcement failed (%s)",
                                   job_id, _rd_err)

            # ── (c-condense) LLM-condense residually unreadable cues ──
            # The enforcer above converged, but cues with no word timings and
            # no idle time to extend into can still ship at 30-100 chars/sec.
            # A professional subtitler condenses that text to fit the window;
            # one batched fail-soft LLM call does the same for the handful of
            # residual offenders (run 44: 10 cues over 30 cps, worst 102).
            if bool(getattr(settings, "SUBTITLE_CONDENSE_OVER_CPS", True)):
                try:
                    translated, _cd_n = await _condense_over_cps_cues(
                        translated, orchestrator, job_id=job_id,
                        model_override=_resolve_polish_model_override(orchestrator))
                    if _cd_n:
                        logger.info(
                            "[%s] Condensed %d unreadably-fast cue(s) to fit "
                            "their display windows", job_id, _cd_n)
                except Exception as _cd_err:
                    logger.warning("[%s] Over-cps condensation skipped (%s)",
                                   job_id, _cd_err)

            # ── (c-roster) Fix ASR-garbled proper nouns on the final text ──
            # The glossary anchors only MINED (recurring) terms; names that
            # surface a few times in music-heavy scenes ship phonetically
            # garbled ("Ail Reese" for Aries, "Gundarium", "Hero Yui",
            # "Trowat", "Katru" — all observed). One extra fail-soft LLM call
            # re-uses the per-job canonical mapping as series evidence, mines
            # TitleCase candidates from the TRANSLATED text, and returns only
            # confident corrections, applied with word-boundary replaces.
            # Runs BEFORE the final dedup so corrections that unify spellings
            # let the dedup see (and drop) true repeats.
            if _will_translate and bool(getattr(
                    settings, "TRANSLATION_ROSTER_CORRECTIONS", True)):
                try:
                    from backend.services.canonical_names import (
                        apply_roster_corrections, resolve_roster_corrections)
                    _rc_texts = [
                        (t.get("text", "") if isinstance(t, dict)
                         else getattr(t, "text", "")) or ""
                        for t in translated
                    ]
                    _rc_map = await resolve_roster_corrections(
                        _rc_texts, orchestrator, job_id=job_id,
                        model_override=_resolve_polish_model_override(orchestrator))
                    if _rc_map:
                        _rc_new, _rc_n = apply_roster_corrections(_rc_texts, _rc_map)
                        if _rc_n:
                            for _seg, _new_text in zip(translated, _rc_new):
                                if isinstance(_seg, dict):
                                    _seg["text"] = _new_text
                                else:
                                    _seg.text = _new_text
                            logger.info(
                                "[%s] Roster corrections applied: %d replacement(s) "
                                "across %d mapping(s)", job_id, _rc_n, len(_rc_map))
                    else:
                        _rc_new = _rc_texts
                    # The glossary is an AUTHORITY, not an input to the model.
                    # A measured run's roster declined every candidate ("27
                    # offered, none confidently corrected") while the series
                    # glossary sat in memory holding the correct spellings, and
                    # the subtitles shipped "Dorlian", "Septum" and "Aires"
                    # anyway. Applying it straight to the text means a run
                    # whose roster abstains still gets the names it knows.
                    from backend.services.canonical_names import (
                        kana_aliases_for_job, respell_text_from_glossary,
                        series_glossary_for_job)
                    _gloss = series_glossary_for_job(job_id)
                    if _gloss:
                        # Kana-derived aliases reach the garbles letter
                        # distance can't: "Kato" is カトル's clipped romaji —
                        # an exact dictionary hit — while against "Quatre"
                        # it scores 0.40 and no safe threshold reaches it.
                        _gl_new, _gl_n, _gl_s = respell_text_from_glossary(
                            _rc_new, _gloss,
                            aliases=kana_aliases_for_job(job_id))
                        if _gl_n:
                            for _seg, _new_text in zip(translated, _gl_new):
                                if isinstance(_seg, dict):
                                    _seg["text"] = _new_text
                                else:
                                    _seg.text = _new_text
                            logger.info(
                                "[%s] Glossary respelled %d name(s) in the "
                                "subtitle text: %s",
                                job_id, _gl_n, "; ".join(_gl_s))
                except Exception as _rc_err:
                    logger.warning("[%s] Roster correction skipped (%s)",
                                   job_id, _rc_err)

            # ── (d) Final dedup on the translated, polished transcript ──
            try:
                from backend.services.transcript_dedup import (
                    collapse_adjacent_duplicates, drop_repetition_loops,
                    collapse_overlapping_duplicates, drop_scattered_duplicates,
                    collapse_repeated_runs, collapse_intra_cue_repetition,
                )
                _tl = [t.model_dump() if hasattr(t, "model_dump") else dict(t) for t in translated]
                _pre_dd = len(_tl)
                _r = 0
                _ic = 0
                # Clean repetition WITHIN a cue first (a line the translator
                # duplicated against itself), so the cross-cue passes then see
                # the cleaned text.
                if getattr(settings, "SUBTITLE_INTRA_CUE_DEDUP_ENABLED", True):
                    _tl, _ic = collapse_intra_cue_repetition(
                        _tl,
                        min_word_run=int(getattr(settings, "SUBTITLE_INTRA_CUE_MIN_WORD_RUN", 4)),
                    )
                # Stretched vocalizations ("Uuuuuuuuuu.", "AAAAAAAA") → capped
                # at 3 glyphs so moans/screams read as sounds, not glyph walls.
                if getattr(settings, "SUBTITLE_VOCALIZATION_COLLAPSE", True):
                    from backend.services.transcript_dedup import collapse_char_runs
                    _tl, _vc = collapse_char_runs(_tl)
                    if _vc:
                        logger.info("[%s] Vocalization collapse: %d cue(s) shortened",
                                    job_id, _vc)
                if _used_whisper_native or _used_llm:
                    # Block-level safety net: drop a whole run of cues that
                    # reappears later (a source double-pass that survived into the
                    # translation as a repeated block).
                    _tl, _r = collapse_repeated_runs(_tl)
                _tl, _a = collapse_adjacent_duplicates(_tl)
                _tl, _o = collapse_overlapping_duplicates(_tl)
                # Repetition-loop drop on the TRANSLATED text. The SOURCE is now
                # deduped BEFORE translation (step a0-pre), so a clean source can no
                # longer seed a translated loop; this is the safety net for repeats
                # the translator ITSELF emits — a small editorial model (the LLM
                # path) routinely echoes the same safe phrase for several distinct
                # source lines ("Oh, did you see this?" ×7). Run it for the LLM and
                # Whisper-native paths (markers are held out separately and genuine
                # short interjections are CAPPED, not erased, so a real recurring
                # line survives). Left off for the pure offline-NMT path, whose 1:1
                # output the original AMV/chorus concern targeted.
                _l = 0
                _s = 0
                if _used_whisper_native or _used_llm:
                    # Scattered-dedup FIRST, on the original counts: collapse short
                    # fragments the translator echoed many times ("real breasts and
                    # you're" ×10) to the first occurrence. 4+ verbatim recurrences
                    # = an artifact; genuine 2–3× interjections are preserved. Run
                    # it before the loop-drop, whose short-interjection cap of 3
                    # would otherwise mask the high counts and leave 3× repeats.
                    _tl, _s = drop_scattered_duplicates(_tl)
                    _tl, _l = drop_repetition_loops(_tl)
                # Sentence-level near-duplicate removal: the two patterns the
                # whole-cue overlap pass can't see — a re-decoded span at
                # SHIFTED times whose translation paraphrases a nearby cue,
                # and a duplicated sentence embedded inside a longer
                # neighboring cue (both shipped in a real run opening
                # narration). Conservative: ≥5 content words per sentence.
                _sd = 0
                if bool(getattr(settings, "SUBTITLE_SENTENCE_DEDUP_ENABLED", True)):
                    from backend.services.transcript_dedup import drop_repeated_sentences
                    _tl, _sd = drop_repeated_sentences(
                        _tl, protected_starts=None if _used_whisper_native or _used_llm else _refrains)
                # Runs of parenthetical-only stage directions ("(Heavy
                # breathing)" ×4 on run 45) collapse to the first cue —
                # one direction reads fine, a run reads as filler.
                try:
                    from backend.services.transcript_dedup import (
                        collapse_stage_direction_runs as _csd)
                    _tl, _sg = _csd(_tl)
                    if _sg:
                        logger.info("[%s] Collapsed %d stage-direction "
                                    "filler cue(s)", job_id, _sg)
                except Exception as _sg_err:
                    logger.debug("[%s] stage-direction collapse skipped: %s",
                                 job_id, _sg_err)
                # Safety net for outro-formula hallucinations that survived (or
                # were introduced by) translation — "Next time…" / "Preview."
                # mid-episode; the real end-of-episode preview is in the
                # protected tail. The source-side pass (a0-pre) catches these
                # in Japanese; this catches the English renderings.
                _os = 0
                try:
                    from backend.services.transcript_dedup import drop_misplaced_outro_stubs
                    _tl, _os = drop_misplaced_outro_stubs(_tl)
                    if _os:
                        logger.info("[%s] Dropped %d misplaced outro-stub cue(s) "
                                    "(mid-episode eyecatch hallucination)",
                                    job_id, _os)
                except Exception as _os_err:
                    logger.debug("[%s] outro-stub drop skipped: %s", job_id, _os_err)
                # Runs of consecutive bare glossary-term cues — music-section
                # hallucinations the translator mapped onto pinned names
                # ("Justlove." / "Space Port." / "Gundanium." over the ED).
                # A single bare name can be real dialogue, so only runs go.
                _bg = 0
                if bool(getattr(settings, "TRANSLATION_BARE_GLOSSARY_RUN_DROP", True)):
                    try:
                        from backend.services.glossary import extract_recurring_terms
                        from backend.services.transcript_dedup import drop_bare_glossary_runs
                        # Terms must be in the LANGUAGE OF THE TRACK being
                        # cleaned: source-mined terms are Japanese script and
                        # can never match the English cues (the run-41 miss —
                        # "Just Love. / Spaceport / Gundarium" all survived).
                        # Mine the translated track itself and union with the
                        # source terms so CJK-target tracks keep working.
                        _bg_terms = (list(extract_recurring_terms(transcript, ""))
                                     + list(extract_recurring_terms(_tl, "")))
                        _tl, _bg = drop_bare_glossary_runs(_tl, _bg_terms)
                    except Exception as _bg_err:
                        logger.debug("[%s] bare-glossary-run drop skipped: %s",
                                     job_id, _bg_err)
                translated = _tl
                if _a or _o or _l or _s or _r or _ic or _sd or _bg:
                    logger.info(
                        "[%s] Translated transcript dedup: %d → %d (%d run, %d adj, "
                        "%d overlap, %d loop, %d scattered, %d intra-cue, "
                        "%d sentence, %d bare-glossary)",
                        job_id, _pre_dd, len(translated), _r, _a, _o, _l, _s, _ic,
                        _sd, _bg)
            except Exception as _dd_err:
                logger.warning("[%s] Translated dedup skipped (%s)", job_id, _dd_err)

            # Re-score readability on the FINAL translated transcript so the UI
            # shows the score of what viewers will actually read (coerced to
            # models — compute_readability_report uses attribute access).
            _tr_readability = None
            try:
                from backend.services.subtitle_formatter import compute_readability_report
                from backend.models import TranscriptSegment as _TSscore
                _score_models = [
                    t if isinstance(t, _TSscore)
                    else _TSscore(**(t.model_dump() if hasattr(t, "model_dump") else t))
                    for t in translated
                ]
                _tr_readability = compute_readability_report(_score_models)
                logger.info(
                    "[%s] Translated transcript readability: grade %s (%.1f/100)",
                    job_id,
                    _tr_readability.get("grade"),
                    _tr_readability.get("score", 0),
                )
            except Exception as _trd_err:
                logger.debug("[%s] Translated readability skipped: %s", job_id, _trd_err)

            # Re-insert the language-neutral music markers we held out of
            # translation so the translated track shows them too.
            _translated_out = [
                t.model_dump() if hasattr(t, "model_dump") else dict(t)
                for t in translated
            ]
            if _music_markers:
                from backend.services.audio_analyzer import merge_markers
                _translated_out = merge_markers(_translated_out, _music_markers)

            # Persist in CHRONOLOGICAL order. Readability splits + re-merged
            # ``[♪ music ♪]`` markers can leave cues out of strict time order,
            # which made the transcript PANEL (it renders the saved order)
            # reshuffle between polls even though the SRT/TXT exports re-sort.
            # Sorting here fixes the data at the source so every consumer — the
            # panel, the exports, and clip subtitle slicing — sees one stable
            # timeline order.
            try:
                _translated_out.sort(key=lambda s: (
                    float((s.get("start") if isinstance(s, dict)
                           else getattr(s, "start", 0)) or 0),
                    float((s.get("end") if isinstance(s, dict)
                           else getattr(s, "end", 0)) or 0)))
            except Exception:
                pass

            # ── Final translation QA (re-translate stragglers, don't just reject) ──
            # The definitive check on the FINAL, polished transcript: whichever
            # engine produced the draft — and after post-edit / resegmentation /
            # readability reflow — detect any cue still in the source language and
            # re-translate it one-by-one with the LLM. This is the QA the earlier
            # steps DON'T do: the transcript step dedups the SOURCE, and the
            # subtitle polisher only refines ALREADY-translated text; neither
            # re-translates source-language stragglers. Idempotent (a clean track
            # has zero leftovers → no-op) and fail-soft, so it can only help.
            try:
                _translated_out = await _llm_cleanup_untranslated(
                    _translated_out, source_lang, target_lang,
                    orchestrator, glossary, job_id)
            except Exception as _qa_err:
                logger.warning("[%s] Final translation QA cleanup skipped (%s)",
                               job_id, _qa_err)

            # ── Final purity gate (the invariant this whole effort enforces) ──
            # A "translation" must NEVER be shipped half-source-language. If the
            # finished track is substantially source-script — a bad NMT/Whisper-
            # native draft slipping through, or a corrupted merge — refuse to
            # persist it: raise so the except below records translation_failed
            # and the (labelled) source transcript is kept, instead of saving
            # Japanese under translated_transcript. Skipped for CJK targets,
            # where CJK output is correct (fraction_untranslated returns 0).
            from backend.services.translator import fraction_untranslated as _frac_unt
            _final_resid = _frac_unt(_translated_out, target_lang)
            if _final_resid > 0.20:
                raise RuntimeError(
                    f"refusing to persist a {100 * _final_resid:.0f}%-source-script "
                    f"translated_transcript (target={target_lang}) — the translation "
                    "did not complete cleanly")

            # ── Persist the translated, polished transcript ──
            # No status pin here: translation now runs BEFORE clip extraction,
            # so the job is NOT terminal yet — the COMPLETE save happens in
            # ``_run_analysis_inner`` after clips. The post-clip caption refresh
            # + Auto-SEO run from ``_run_post_clip_followups`` using ``_result``.
            # Final hygiene pass: drop any duplicate / source-language cue before
            # storing (a clean track is unchanged) so a later interrupted resume
            # has a clean base to work from.
            try:
                from backend.services.transcript_sanitize import (
                    sanitize_translated_transcript, merge_transcript_fragments)
                # Always-on punctuation tidy at the persist boundary. tidy runs
                # per-cue at translation time, but boundary artifacts can be
                # introduced AFTER it — a cue that shipped ". And you?" (stray
                # leading period from a cross-cue split) or an inline grunt
                # ("Yes, Mmm...") reached persist untidied. Re-applying the same
                # conservative, idempotent pass here catches them no matter what
                # produced them (cleanup re-translate, fragment redistribution).
                try:
                    from backend.services.translator import tidy_punctuation_artifacts
                    _tidy_n = 0
                    for _seg in _translated_out:
                        _t0 = (_seg.get("text") if isinstance(_seg, dict)
                               else getattr(_seg, "text", "")) or ""
                        _t1 = tidy_punctuation_artifacts(_t0)
                        if _t1 != _t0:
                            _tidy_n += 1
                            if isinstance(_seg, dict):
                                _seg["text"] = _t1
                            else:
                                _seg.text = _t1
                    if _tidy_n:
                        logger.info("[%s] Tidied %d translated cue(s) at persist "
                                    "(leading-period / inline-grunt artifacts)",
                                    job_id, _tidy_n)
                except Exception:
                    pass
                _san, _san_changed = sanitize_translated_transcript(
                    _translated_out, target_lang,
                    protected_starts=None if _used_whisper_native or _used_llm else _refrains)
                if _san_changed:
                    logger.info("[%s] Sanitized translated_transcript before persist: %d → %d",
                                job_id, len(_translated_out), len(_san))
                    _translated_out = _san
                # Collapse a sung opening/ending THEME (mis-transcribed as
                # duplicated, garbled dialogue) into a single "[♪ … theme ♪]"
                # marker — the way official subs do — keyed on chorus repetition
                # so it never eats spoken lines and a next-episode preview is kept.
                try:
                    # AUDIO-KEYED first: the spectral classifier already told
                    # us which regions are sustained music with no speech in
                    # them, and that answer does not change with how the LLM
                    # phrased the lyrics this run. The text-based pass below
                    # then handles whatever the audio could not (classifier
                    # unavailable, a theme mixed under dialogue).
                    _thm_wav = os.path.join(
                        database._job_dir(job_id), "audio.wav")
                    try:
                        from backend.services.audio_analyzer import (
                            music_spans_cached, raw_music_spans_cached)
                        from backend.services.transcript_sanitize import (
                            collapse_theme_by_music_spans)
                        if os.path.isfile(_thm_wav):
                            _mspans = await music_spans_cached(_thm_wav)
                            # The weak tier: a sung theme's vocals classify
                            # as speech, so no OP/ED span EVER qualifies
                            # above (measured — the only qualified spans
                            # were mid-episode instrumentals). The raw
                            # fragments plus lyric-shaped text agreeing is
                            # the signal that survives that.
                            _rawm = await raw_music_spans_cached(_thm_wav)
                            # SOURCE-side chorus repetition — the phrasing-
                            # independent theme evidence. The translated-side
                            # detection shipped the same episode's ED as 10-14
                            # dialogue cues on runs where the LLM punctuated
                            # the lyrics as sentences, while the Whisper-JA
                            # text underneath repeated its chorus identically
                            # on every one of those runs.
                            try:
                                from backend.services.transcript_sanitize import (
                                    source_chorus_spans)
                                _sspans = source_chorus_spans(_trans_input)
                            except Exception:
                                _sspans = []
                            if _sspans:
                                logger.info(
                                    "[%s] Source-track chorus spans: %s",
                                    job_id, ", ".join(
                                        f"{a:.0f}-{b:.0f}s"
                                        for a, b in _sspans))
                            _amt, _amt_changed = collapse_theme_by_music_spans(
                                _translated_out, list(_mspans) + _sspans,
                                target_lang, raw_music=_rawm)
                            if _amt_changed:
                                logger.info(
                                    "[%s] Theme collapsed from AUDIO music "
                                    "spans: %d → %d cue(s) (%d strong span(s), "
                                    "%d raw fragment(s))", job_id,
                                    len(_translated_out), len(_amt),
                                    len(_mspans), len(_rawm))
                                _translated_out = _amt
                            elif _mspans or _rawm:
                                logger.info(
                                    "[%s] Audio theme collapse: %d strong "
                                    "span(s) / %d raw fragment(s), none "
                                    "qualified — falling back to the text "
                                    "pass", job_id, len(_mspans), len(_rawm))
                    except Exception as _amt_e:
                        logger.warning(
                            "[%s] Audio-keyed theme collapse skipped (%s)",
                            job_id, _amt_e)
                    from backend.services.transcript_sanitize import (
                        collapse_song_choruses, dedupe_theme_markers)
                    _thm, _thm_changed = collapse_song_choruses(_translated_out, target_lang)
                    if _thm_changed:
                        logger.info("[%s] Collapsed sung theme chorus to marker: %d → %d cue(s)",
                                    job_id, len(_translated_out), len(_thm))
                        _translated_out = _thm
                    # Whichever pass minted the marker, its START answers to
                    # the audio: a cue hallucinated at 0:00.000 can anchor a
                    # chorus run, but it cannot conjure sound — if the
                    # classifier heard nothing before ~25s, no theme started
                    # before that. This is what ends the 0:00-vs-0:30
                    # oscillation of the opening marker between runs.
                    try:
                        from backend.services.audio_analyzer import (
                            first_audio_onset_cached)
                        from backend.services.transcript_sanitize import (
                            clamp_theme_marker_starts)
                        if os.path.isfile(_thm_wav):
                            _onset = await first_audio_onset_cached(_thm_wav)
                            # The classifier's onset is a CEILING, not the
                            # truth: on the measured episode it heard nothing
                            # before 61s while the song starts at ~26s (its
                            # silence floor sleeps through the quiet intro),
                            # and clamping a 0:00 marker to it lands half a
                            # minute late. Whisper's own first source cue is
                            # the earlier, more trustworthy witness — it
                            # decoded actual singing. Use whichever heard
                            # sound FIRST, ignoring near-zero phantoms.
                            try:
                                _src_first = min(
                                    (float(getattr(s, "start", None)
                                           if not isinstance(s, dict)
                                           else s.get("start")) or 0.0
                                     for s in (_trans_input or [])
                                     if (float(getattr(s, "start", None)
                                               if not isinstance(s, dict)
                                               else s.get("start")) or 0.0)
                                     > 1.5),
                                    default=None)
                            except Exception:
                                _src_first = None
                            if _src_first is not None:
                                _onset = (min(_onset, _src_first)
                                          if _onset is not None else _src_first)
                            _cl, _cl_notes = clamp_theme_marker_starts(
                                _translated_out, _onset)
                            if _cl_notes:
                                logger.info(
                                    "[%s] Theme marker anchor clamped to "
                                    "audio: %s", job_id,
                                    "; ".join(_cl_notes))
                                _translated_out = _cl
                    except Exception as _cl_e:
                        logger.debug("[%s] Marker onset clamp skipped (%s)",
                                     job_id, _cl_e)
                    # Both passes mint markers and they do not agree on where
                    # the theme is; an episode has one of each.
                    _dd = dedupe_theme_markers(_translated_out)
                    if len(_dd) != len(_translated_out):
                        logger.info(
                            "[%s] Dropped %d duplicate theme marker(s)",
                            job_id, len(_translated_out) - len(_dd))
                        _translated_out = _dd
                    # Fold bare ASR "[Music]" tags onto the styled marker and
                    # drop a marker that merely repeats the one before it. This
                    # lives on the MAIN path, not only the post-recovery one —
                    # wiring it there alone left two untranslated-looking
                    # "[Music]" cues in the shipped file of a measured run.
                    from backend.services.transcript_sanitize import normalize_markers
                    _nm, _nm_notes = normalize_markers(_translated_out)
                    if _nm_notes:
                        logger.info("[%s] Markers normalized: %d → %d cue(s) — %s",
                                    job_id, len(_translated_out), len(_nm),
                                    "; ".join(_nm_notes[:6]))
                        _translated_out = _nm
                except Exception:
                    pass
                # Repair the over-splits the plain merge can't reach — a
                # bare-punctuation cue ("."), a dangling title abbreviation
                # ("Mr." alone, name on the next cue), and an ellipsis-split word
                # ("Am Wu…" / "…Fey.") — each of which reads badly AND hands the
                # karaoke highlight a junk target. Runs first so the merge/split
                # below see whole tokens. Idempotent, fail-soft.
                try:
                    from backend.services.transcript_sanitize import repair_fragment_cues
                    _rep, _rep_changed = repair_fragment_cues(_translated_out, target_lang)
                    if _rep_changed:
                        logger.info("[%s] Repaired fragment cues (bare-punct / "
                                    "abbrev / ellipsis-bridge): %d → %d cue(s)",
                                    job_id, len(_translated_out), len(_rep))
                        _translated_out = _rep
                except Exception:
                    pass
                # ── Echo suppression + junk filter ──
                # Independent decodes of the same audio (main pass, second
                # listen, post-COMPLETE recovery) translate separately, so one
                # line can ship two to four times; and hole-filling residue
                # ("*Grunt* *grunt*", a 5.8 s "Ha ha") occupies beats whose
                # real dialogue is missing. Both run BEFORE the fragment merge
                # so a duplicate pair is never welded into one long cue.
                try:
                    from backend.services.transcript_sanitize import (
                        drop_junk_cues, drop_repetition_bursts,
                        suppress_echo_cues)
                    # Bursts FIRST: a packed run of sub-minimum cues restating
                    # content that already aired sits outside the echo
                    # suppressor's neighbour window, and clearing it keeps the
                    # burst's cues from being paired off one at a time below.
                    _pre_burst = len(_translated_out)
                    _translated_out, _bursts = drop_repetition_bursts(
                        _translated_out)
                    if _bursts:
                        logger.info(
                            "[%s] Repetition bursts: %d → %d cue(s), dropped %s",
                            job_id, _pre_burst, len(_translated_out),
                            "; ".join(_bursts[:6]))
                    _pre_echo = len(_translated_out)
                    _translated_out, _echoes = suppress_echo_cues(
                        _translated_out, protected_starts=None if _used_whisper_native or _used_llm else _refrains)
                    if _echoes:
                        logger.info(
                            "[%s] Echo suppression: %d → %d cue(s), dropped %s",
                            job_id, _pre_echo, len(_translated_out),
                            "; ".join(_echoes[:6]))
                    _pre_junk = len(_translated_out)
                    _translated_out, _junk = drop_junk_cues(_translated_out)
                    if _junk:
                        logger.info(
                            "[%s] Junk-cue filter: %d → %d cue(s), dropped %s",
                            job_id, _pre_junk, len(_translated_out),
                            "; ".join(_junk[:6]))
                except Exception as _echo_e:
                    logger.warning("[%s] Echo/junk cleanup skipped (%s)",
                                   job_id, _echo_e)
                # Fold Whisper's mid-sentence fragment splits ("It's just the" /
                # "number 21.") back into whole utterances so the translate panel
                # + SRT read as sentences, not 2-4-word slivers. Idempotent.
                _merged, _merged_changed = merge_transcript_fragments(_translated_out, target_lang)
                if _merged_changed:
                    logger.info("[%s] Merged translated_transcript fragments: %d → %d cue(s)",
                                job_id, len(_translated_out), len(_merged))
                    _translated_out = _merged
                # The complement pass: split multi-sentence RUN-ON cues at
                # sentence boundaries (YouTube-style one-thought-per-cue).
                # Disjoint from the merge above (merge only touches cues with
                # NO sentence-final punctuation; split only cues with ≥2
                # complete sentences), so they never fight.
                if bool(getattr(settings, "TRANSCRIPT_SPLIT_RUNON_CUES", True)):
                    from backend.services.transcript_sanitize import (
                        drop_junk_cues, split_run_on_cues)
                    _split, _split_changed = split_run_on_cues(_translated_out, target_lang)
                    if _split_changed:
                        logger.info("[%s] Split run-on translated cues: %d → %d cue(s) "
                                    "(one thought per cue)",
                                    job_id, len(_translated_out), len(_split))
                        _translated_out = _split
                        # Splitting can MINT junk: a measured run carried
                        # "Dialogue end. Sound effect" as one cue past the
                        # junk filter (too many words to convict), and the
                        # split above cut it into two annotation cues that
                        # shipped. Anything the split creates gets re-vetted.
                        _translated_out, _post_junk = drop_junk_cues(_translated_out)
                        if _post_junk:
                            logger.info(
                                "[%s] Junk-cue filter (post-split): dropped %s",
                                job_id, "; ".join(_post_junk[:6]))
            except Exception:
                pass

            # ── Conform to an operator reference transcript (e.g. YouTube's
            # captions) — the surest way to match a known-good source's words,
            # timing and segmentation. Opt-in (blank = no-op), fail-soft. Runs
            # LAST so it overrides ClipAI's own segmentation with the reference.
            _ref_txt = str(getattr(settings, "TRANSLATION_REFERENCE_SUBTITLES", "") or "").strip()
            if _ref_txt:
                try:
                    from backend.services.reference_transcript import conform_to_reference
                    _ref_mode = str(getattr(settings, "TRANSLATION_REFERENCE_MODE", "adopt") or "adopt")
                    _conf, _conf_changed = conform_to_reference(
                        _translated_out, _ref_txt, mode=_ref_mode)
                    if _conf_changed:
                        logger.info(
                            "[%s] Conformed translated_transcript to reference "
                            "(mode=%s): %d → %d cue(s)",
                            job_id, _ref_mode, len(_translated_out), len(_conf))
                        _translated_out = _conf
                except Exception as _ref_e:
                    logger.warning("[%s] Reference conform skipped (%s)", job_id, _ref_e)

            # ── Export-parity timing normalization (single source of truth) ──
            # collapse_song_choruses (which mints the [♪ … theme ♪] marker across a
            # whole sung region), repair/merge_fragments and split_run_on_cues all
            # run AFTER the last readability pass above, so without this the
            # PERSISTED rows still carry an over-long marker (one shipped at 99.5 s)
            # and cues touching at 0 ms. Every non-SRT surface renders these rows —
            # the transcript panel, the NLE preview, and the burned-in subtitles on
            # exported clips — so normalizing here is what makes them agree with the
            # SRT download. Both helpers are count-preserving, text-preserving and
            # idempotent: they only pull an over-long end earlier and nudge touching
            # cues apart, never merging, splitting or reordering.
            # ── Voice attestation: no subtitle over silent audio ──
            # The final audio-truth gate. Wherever a phantom cue comes from
            # (mistimed recovery, orphan LLM output, hallucinated decode over
            # music), the one property it cannot fake is voiced audio under
            # its window — a measured run shipped an 11-cue block at 0:00-0:09
            # over the silence before the opening theme. Markers exempt,
            # fail-soft without a VAD map.
            try:
                from backend.services.speech_coverage import attest_cues_to_voice
                _att_audio = os.path.join(database._job_dir(job_id), "audio.wav")
                if os.path.isfile(_att_audio):
                    _translated_out, _voiceless = attest_cues_to_voice(
                        _translated_out, _att_audio)
                    if _voiceless:
                        logger.info(
                            "[%s] Voice attestation dropped %d cue(s) with no "
                            "voiced audio under them: %s",
                            job_id, len(_voiceless), "; ".join(_voiceless[:6]))
            except Exception as _att_e:
                logger.warning("[%s] Voice attestation skipped (%s)",
                               job_id, _att_e)

            # ── Reading-experience passes (text + dwell, no reordering) ──
            # Both run AFTER every merge/split/marker transform, so they see
            # the final cue sequence: an ellipsis pair must survive to export,
            # and a stub's dwell is only knowable once its neighbours are
            # fixed. Idempotent and fail-soft.
            try:
                from backend.services.subtitle_formatter import (
                    cap_stub_dwell, heal_split_ellipsis,
                    mark_sentence_continuations)
                # Heal FIRST: a previous run of this pass plus the readability
                # merges can already have welded a marked pair into one cue,
                # and marking on top of that would compound it.
                heal_split_ellipsis(_translated_out)
                _pre_cont = sum(
                    1 for _c in _translated_out
                    if str((_c.get("text") if isinstance(_c, dict)
                            else getattr(_c, "text", "")) or "").strip().endswith("…"))
                _translated_out = mark_sentence_continuations(_translated_out)
                _post_cont = sum(
                    1 for _c in _translated_out
                    if str((_c.get("text") if isinstance(_c, dict)
                            else getattr(_c, "text", "")) or "").strip().endswith("…"))
                if _post_cont > _pre_cont:
                    logger.info(
                        "[%s] Marked %d cross-cue sentence continuation(s) with "
                        "ellipses (professional convention)",
                        job_id, _post_cont - _pre_cont)
                _translated_out = cap_stub_dwell(_translated_out)
            except Exception as _rd_e:
                logger.warning("[%s] Reading-experience passes skipped (%s)",
                               job_id, _rd_e)

            try:
                from backend.services.subtitle_formatter import (
                    clamp_cue_durations, enforce_min_gap,
                )
                _translated_out = clamp_cue_durations(_translated_out)
                _translated_out = enforce_min_gap(
                    _translated_out,
                    min_gap_s=float(
                        getattr(settings, "SUBTITLE_MIN_GAP_MS", 42)) / 1000.0,
                )
            except Exception as _norm_e:
                logger.warning(
                    "[%s] Persist-time cue timing normalization skipped (%s)",
                    job_id, _norm_e)

            logger.info(
                "[%s] Persisting translated_transcript (%d segments)",
                job_id, len(_translated_out),
            )
            _update_kwargs = {"translated_transcript": _translated_out}
            if _tr_readability is not None:
                _update_kwargs["transcript_readability"] = _tr_readability
            await database.update_job_status(job_id, **_update_kwargs)

            # Push the FINAL (translated) readability to any open Analysis page
            # right away. The readability card reads ``job.transcript_readability``,
            # which is first written with the PRELIMINARY source-language pass
            # (the raw JA transcript, scored with CJK limits → a low grade); the
            # English re-score above is the score of what viewers actually read,
            # but without this live event the open page can keep showing the
            # stale source grade. Trim the per-cue ``violations`` so the socket
            # frame stays small — the card only reads the summary fields.
            if _tr_readability is not None:
                try:
                    _rd_summary = {k: v for k, v in _tr_readability.items()
                                   if k != "violations"}
                    await broadcast_ws(job_id, {
                        "type": "readability",
                        "transcript_readability": _rd_summary,
                    })
                except Exception:
                    pass

            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "subtitle_translation",
                "status": "complete",
                "message": f"Subtitles translated to {target_name} ({len(_translated_out)} segments)",
            })
            logger.info("[%s] Translate+polish complete: %d %s segments persisted "
                        "(via %s)",
                        job_id, len(_translated_out), target_lang,
                        "Whisper native translate" if _used_whisper_native else "offline NMT")

            # Visible, persisted success state (Task 3) + outcome contract.
            await _set_translation_status(job_id, "translated", None)
            # Stage checkpoint: the FINAL (translated + polished + resegmented
            # + deduped) cues — a resume re-persists these instead of re-paying
            # the whole translate chain. Best-effort.
            await stage_checkpoints.save_stage_checkpoint(
                job_id, "translation",
                {"segments": _translated_out, "readability": _tr_readability},
                signature=_tr_signature)
            _result.update(
                translated=True,
                source_transcript=_as_dicts(transcript),
                target_transcript=_translated_out,
                seo_transcript=_translated_out,
            )
            return _result

        except Exception as e:
            # Fail loudly + visibly (Task 2/3). A rate-limited / unavailable
            # model gets a specific, actionable message; we NEVER persist the
            # source under translated_transcript (the changed==0 guard above
            # raised, so nothing was relabelled). The pipeline continues to clip
            # extraction + finalization with the polished SOURCE-LANGUAGE
            # transcript (labelled as such, never as a translation), and the
            # failure is surfaced in the job's
            # translation_status + pipeline_warnings and over the websocket.
            if isinstance(e, TranslationRateLimitedError):
                _msg = ("Translation model rate-limited or unavailable — offline "
                        "model (NMT) or a paid/local model is recommended")
                _status_label = "translation_failed (rate-limited)"
            elif isinstance(e, TranslationFailedError):
                _msg = f"Translation did not complete — {str(e)[:120]}"
                _status_label = "translation_failed"
            else:
                _msg = f"Translation failed: {str(e)[:120]}"
                _status_label = "translation_failed"
            logger.error("[%s] %s: %s — keeping the source-language transcript "
                         "(deduped, NOT a translation)",
                         job_id, _status_label, e, exc_info=True)
            try:
                _record_pipeline_warning(job_id, f"Subtitle translation failed: {_msg}")
            except Exception:
                pass
            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "subtitle_translation",
                "status": "failed",
                "state": "translation_failed",
                "message": _msg,
            })
            # Visible, persisted failure state (Task 3) so a planned-but-missing
            # translation never presents as a clean COMPLETE with source subs.
            await _set_translation_status(job_id, "translation_failed", _msg)
            _result["failed_reason"] = _msg
            # Fall through: polish + dedup still run on the source transcript so
            # the job stays usable (and never ships Japanese labelled English).

    # Reached when no translation was needed OR translation failed above.
    # Polish the source transcript (if the critical path didn't already), run a
    # guaranteed dedup + timing pass (Task 5 — so a translation failure can't
    # leave duplicate cues in the shipped transcript). The polished SOURCE
    # transcript is returned so ``_run_analysis_inner`` persists IT (never raw)
    # and Auto-SEO seeds from it post-clips.
    await _polish_source_if_needed()
    await _dedup_source_transcript()
    _src_final = _as_dicts(transcript)
    _result.update(source_transcript=_src_final, seo_transcript=_src_final)
    return _result


# Reframer/planner env flags that change the engine's perception or plan.
# Folded into the engine-checkpoint signature so flipping any of them
# invalidates a saved checkpoint (the next run re-runs the engine) instead of
# silently resuming with the previous behavior.
_PLANNER_ENV_FLAGS = (
    "CLIPAI_ANIME_ANCHOR", "CLIPAI_MUSIC_BEAT_SNAP", "CLIPAI_GAMEPLAY_TRACKER",
    "CLIPAI_EDITORIAL_PRIOR", "CLIPAI_THIRDS_BIAS", "CLIPAI_GAZE_LEAD_ROOM_V2",
    "REFRAMER_MAX_SAMPLES", "REFRAMER_SAMPLE_FPS", "REFRAMER_MIN_SAMPLE_FPS",
)


def _planner_fingerprint() -> str:
    """Stable fingerprint of the env flags that steer the reframer engine."""
    return ";".join(f"{k}={os.environ.get(k, '')}" for k in _PLANNER_ENV_FLAGS)


# Strong refs to in-flight SEO warm-up tasks so the event loop can't GC them
# mid-flight; done tasks remove themselves.
_seo_warm_tasks: set = set()


def _warm_translation_model(job_id: str, after: Optional[asyncio.Task] = None) -> None:
    """Fire-and-forget: load the Ollama translation model into VRAM as soon
    as the Companion's whisper sidecar releases (``after``), while faces are
    still being detected. The polish/MTPE stages that follow then start on a
    warm model instead of paying the cold load + first-batch probe latency.
    Non-blocking; swallows every failure — a missed warm-up just means the
    old cold-start behavior."""
    async def _warm():
        try:
            if after is not None:
                try:
                    await after     # VRAM must actually be free first
                except Exception:
                    pass
            model = (getattr(settings, "OLLAMA_TRANSLATION_MODEL", "") or "").strip()
            if not model or not (getattr(settings, "OLLAMA_HOST", "") or "").strip():
                return
            from backend.services import ollama_registry as _reg
            host = await _reg.pick_host(required_model=model)
            if host is None:
                return
            import httpx
            async with httpx.AsyncClient(timeout=180.0) as client:
                await client.post(
                    f"{str(host.url).rstrip('/')}/api/generate",
                    json={"model": model, "prompt": "ok", "stream": False,
                          "options": {"num_predict": 1}})
            logger.info(
                "[%s] Translation model %s pre-warmed on %s — polish/MTPE "
                "skip the cold load", job_id, model, host.name or host.url)
        except Exception as e:
            logger.debug("[%s] translation-model warm-up skipped (%s)", job_id, e)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    try:
        task = loop.create_task(_warm())
        _seo_warm_tasks.add(task)
        task.add_done_callback(_seo_warm_tasks.discard)
    except Exception as e:
        logger.debug("[%s] translation warm-up not scheduled (%s)", job_id, e)


def _warm_seo_intelligence(job_id: str) -> None:
    """Fire-and-forget warm-up of the daily trend brief + the weekly platform
    rules refresh. Non-blocking; swallows every failure (including 'no event
    loop running' in sync test contexts)."""
    async def _warm():
        try:
            from backend.services.trend_brief import get_trend_brief
            await get_trend_brief("both", "")
        except Exception as e:
            logger.debug("[%s] trend-brief warm-up skipped (%s)", job_id, e)
        try:
            from backend.services.platform_rules_research import (
                maybe_refresh_platform_rules,
            )
            await maybe_refresh_platform_rules()
        except Exception as e:
            logger.debug("[%s] platform-rules refresh skipped (%s)", job_id, e)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop (sync/test context) — skip rather than warm.
        logger.debug("[%s] SEO warm-up not scheduled (no event loop)", job_id)
        return
    try:
        task = loop.create_task(_warm())
        _seo_warm_tasks.add(task)
        task.add_done_callback(_seo_warm_tasks.discard)
    except Exception as e:
        logger.debug("[%s] SEO warm-up not scheduled (%s)", job_id, e)


async def run_analysis(job_id: str, resume: bool = False):
    """Execute the full analysis pipeline for a video job.

    ``resume=False`` (the default for every user-initiated run — upload,
    import, re-analyze) is a FRESH run: any saved checkpoint from a previous
    run is discarded so detection, Whisper transcription, and translation all
    run fresh. ``resume=True`` is used ONLY by the startup auto-resume of a job
    that was interrupted mid-analysis, where reusing the saved detection +
    transcription to continue where it left off is the whole point.
    """
    # Clear any stale finalization gate from a previous run so this run's
    # progress writes (and the QUEUED reset below) aren't suppressed.
    _finalizing_jobs.discard(job_id)
    # Set up cancellation event for this job. Keep a handle on THIS run's
    # event so the finally-cleanup only pops its own registration — a revived
    # run registers its event while the dying run is still unwinding, and an
    # unguarded pop would strip the NEW run's cancel wiring.
    _my_cancel_event = _cancel_events[job_id] = asyncio.Event()
    sem = get_semaphore()

    # Warm today's SEO intelligence in the background, alongside everything
    # else (transcription included): the clip JUDGE reads the trend-brief
    # cache synchronously and runs BEFORE the auto-SEO stage that used to be
    # the first warmer — so the first job of each day was judged trend-blind.
    # Also lazily kicks the weekly platform-rules self-research (throttled on
    # disk). Fire-and-forget and fail-soft: a trends problem must never slow
    # or fail the pipeline.
    _warm_seo_intelligence(job_id)
    # Make sure the Companion actually HAS the models the LLM stages want —
    # the registry prefers it, but only for installed models; a missing
    # llava/qwen silently lands those stages on the small local card.
    try:
        from backend.services.companion_models import ensure_companion_models
        ensure_companion_models(job_id)
    except Exception:
        pass
    # Version handshake: an OUTDATED Companion app fails silently (its proxy
    # just 404s the routes it doesn't have — vision offload, warm-up), so
    # compare its /v1/health version against what this build expects and put
    # a visible warning in the Processing Log naming the fix.
    try:
        from backend.services.companion_version import check_companion_version
        check_companion_version(job_id)
    except Exception:
        pass

    # Broadcast immediately so the Analysis page shows status while waiting
    # for the semaphore (especially when another analysis is already running)
    # protect_terminal=False: this is the deliberate reset that re-runs a
    # job which may currently be COMPLETE/FAILED — it MUST be allowed to
    # move the status back out of a terminal state. Every later progress
    # write keeps the default guard on.
    await _update_progress(
        job_id, JobStatus.QUEUED, 1,
        "Preparing analysis pipeline...",
        protect_terminal=False,
    )

    async with sem:
        # Register this run's task so the stall watchdog can cancel a WEDGED
        # run (a hung native call never reaches a cooperative cancel check).
        _cur_task = asyncio.current_task()
        if _cur_task is not None:
            _run_tasks[job_id] = _cur_task
        # Start heartbeat for this job
        hb = _PipelineHeartbeat(job_id, interval=15.0)
        _heartbeats[job_id] = hb
        hb.start()
        # Resolve the job's owner so we can apply their per-user
        # settings (API keys + model picks + whisper choices) over the
        # global config for the lifetime of this analysis. Falls back
        # to a no-op overlay when the job has no owner (legacy data).
        from backend.app.auth.settings_overlay import overlay_user_settings
        _job_for_owner = await database.load_job(job_id)
        _owner_id = getattr(_job_for_owner, "owner_user_id", "") if _job_for_owner else ""
        # Stamp the job identity into the request context: every outbound
        # remote call (Ollama hosts, remote Whisper, the GPU Companion)
        # attaches it as X-ClipAI-Job-Id / -Job-Title / -Stage headers so
        # the Companion can show "what is ClipAI running on my GPU" live.
        try:
            from backend.services.request_context import set_job
            set_job(job_id, getattr(_job_for_owner, "filename", "") or "")
        except Exception:
            pass
        try:
            async with overlay_user_settings(_owner_id) as _overlay:
                if _overlay:
                    logger.info(
                        "[%s] applied per-user settings overlay: %d keys (owner=%s)",
                        job_id,
                        sum(1 for k, v in _overlay.items() if v),
                        (_owner_id or "")[:8],
                    )
                await _run_analysis_inner(job_id, resume=resume)
        except asyncio.CancelledError:
            # The TASK was cancelled (asyncio's CancelledError is a
            # BaseException — nothing below catches it). Two sources: the
            # stall watchdog killing a WEDGED run, or an external task
            # cancellation (e.g. server shutdown), which must keep
            # propagating.
            if job_id in _user_abort_pending:
                # User abort (Cancel import): record the job CANCELLED — a
                # bare re-raise would leave it PROCESSING forever with no
                # task behind it, and the bulk runner waiting on a status
                # that can never become terminal. Checked FIRST: user intent
                # outranks a concurrent stall verdict, so a job the user
                # cancelled is never resurrected by the revive branch.
                _user_abort_pending.discard(job_id)
                logger.info("[%s] cancelled by user (aborted mid-stage)", job_id)
                await database.update_job_status(
                    job_id,
                    status=JobStatus.CANCELLED,
                    progress_message="Cancelled by user",
                )
                try:
                    await broadcast_ws(job_id, {
                        "type": "cancelled",
                        "message": "Job cancelled by user",
                    })
                except Exception:
                    pass
            elif job_id in _stall_revive_pending:
                # The watchdog already requeued the job — start the resume
                # now. The new task blocks on the pipeline semaphore until
                # this run's `async with sem` exits, so runs never overlap.
                # The wedged worker thread is abandoned (nothing can kill a
                # thread stuck in native code) but the pipeline, its
                # semaphore, and the job all move on. spawn_analysis holds a
                # strong reference — a bare create_task is only weakly
                # referenced by the loop and can be GC'd mid-run, silently
                # killing the revived run.
                _stall_revive_pending.discard(job_id)
                logger.warning(
                    "[%s] stalled run cancelled — scheduling checkpoint "
                    "resume", job_id)
                spawn_analysis(job_id, resume=True)
            elif job_id in _stall_fail_pending:
                # Watchdog already marked the job FAILED with the stall
                # message — don't overwrite it with "Cancelled by user".
                _stall_fail_pending.discard(job_id)
                try:
                    await broadcast_ws(job_id, {
                        "type": "error",
                        "message": "Analysis stalled and was stopped",
                    })
                except Exception:
                    pass
            else:
                raise
        except CancelledError:
            logger.info(f"Job {job_id} cancelled by user")
            await database.update_job_status(
                job_id,
                status=JobStatus.CANCELLED,
                progress_message="Cancelled by user",
            )
            await broadcast_ws(job_id, {
                "type": "cancelled",
                "message": "Job cancelled by user",
            })
        except Exception as e:
            logger.exception(f"Analysis pipeline failed for {job_id}")
            # Preserve last known progress so the frontend can show where it
            # failed instead of the bar collapsing to 0%.
            current = await database.load_job(job_id)
            last_pct = current.progress if current and current.progress else 0
            await database.update_job_status(
                job_id,
                status=JobStatus.FAILED,
                progress=last_pct,
                progress_message=f"Failed at {last_pct}%: {str(e)[:120]}",
                error=str(e),
            )
            await broadcast_ws(job_id, {
                "type": "error",
                "message": f"Analysis failed: {str(e)}",
            })
        finally:
            # Stop heartbeat and clean up. Every registry pop is guarded to
            # only remove THIS run's own entry: a stall-revived successor
            # starts registering while this run is still unwinding, and an
            # unguarded pop would strip the new run's wiring instead.
            hb.stop()
            if _heartbeats.get(job_id) is hb:
                _heartbeats.pop(job_id, None)
            if _run_tasks.get(job_id) is _cur_task:
                _run_tasks.pop(job_id, None)
            if _cancel_events.get(job_id) is _my_cancel_event:
                _cancel_events.pop(job_id, None)
            # Any pending-verdict flag still standing here is stale — every
            # branch that acts on one consumed it above, and a leftover flag
            # would corrupt the NEXT run's cancellation handling (e.g. a
            # lingering revive flag turning a user cancel into a resume).
            _stall_revive_pending.discard(job_id)
            _stall_fail_pending.discard(job_id)
            _user_abort_pending.discard(job_id)
            _finalizing_jobs.discard(job_id)
            _last_scalar_progress.pop(job_id, None)
            try:
                from backend.services import companion_progress
                # Tell the Companion the job has ended so its active-job display
                # clears immediately (not after the 45s staleness window).
                companion_progress.job_ended(job_id)
            except Exception:
                pass
            try:
                from backend.services.request_context import clear as _ctx_clear
                _ctx_clear()
            except Exception:
                pass
            # Cancel a straggling background source-hash task (normal runs
            # awaited + consumed it long before this).
            _hash_straggler = _bg_hash_tasks.pop(job_id, None)
            if _hash_straggler is not None and not _hash_straggler.done():
                _hash_straggler.cancel()
            # Even when the job didn't finish cleanly, persist whatever
            # stage timings + warnings we collected so the UI can show
            # where it died. Best-effort: any DB error is logged but
            # never re-raised from the cleanup path.
            try:
                from backend.services.pipeline_helpers import _drain_stage_locations
                _t, _w = _drain_pipeline_telemetry(job_id)
                _locs = _drain_stage_locations(job_id)
                if _t or _w or _locs:
                    _kw = dict(timings=_t, pipeline_warnings=_w)
                    if _locs:
                        _kw["stage_locations"] = _locs
                    await database.update_job_status(job_id, **_kw)
            except Exception as _te:
                logger.info("[%s] telemetry drain failed: %s", job_id, _te)


def _select_dominant_face(faces, last_x=None):
    """Pick the most prominent face from a list of FaceInfo objects.

    Scoring:
      - 35% face size (larger = closer to camera = more important)
      - 25% lip motion (speaking subject is usually the focus)
      - 15% centeredness (cinematographers frame subjects near center)
      - 25% continuity (prefer tracking the same subject as last frame)

    Returns the winning FaceInfo, or None if faces is empty.
    """
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    best = None
    best_score = -1.0
    for f in faces:
        # Size score — larger face area = more prominent (max at 5% of frame)
        area = f.width * f.height / 10000.0  # normalize: 100*100=10000
        size_score = min(1.0, area / 0.05)

        # Lip motion score — speaking subjects are the focus
        lip_score = min(1.0, f.lip_aperture / 0.05) if f.lip_aperture > 0 else 0.0

        # Centeredness — subjects near frame center are typically the focus
        center_dist = abs(f.nose_x - 50) / 50.0
        center_score = 1.0 - center_dist

        # Continuity — prefer the subject we were already tracking
        continuity_score = 0.0
        if last_x is not None:
            x_dist = abs(f.nose_x - last_x)
            if x_dist < 15:
                continuity_score = 1.0 - (x_dist / 15.0)

        total = (
            0.35 * size_score
            + 0.25 * lip_score
            + 0.15 * center_score
            + 0.25 * continuity_score
        )
        if total > best_score:
            best_score = total
            best = f

    return best


async def _run_analysis_inner(job_id: str, resume: bool = False):
    job = await database.load_job(job_id)
    if not job:
        raise RuntimeError(f"Job {job_id} not found")

    # Fresh (user-initiated) run: discard any checkpoint from a previous run so
    # nothing is silently reused — fresh detection, fresh Whisper, fresh
    # translation. Only the startup auto-resume (resume=True) keeps checkpoints.
    if not resume:
        try:
            pipeline_checkpoint.clear_checkpoints(job_id)
        except Exception as _clr_err:
            logger.info("[%s] checkpoint clear skipped (%s)", job_id, _clr_err)

    video_path = job.file_path
    job_dir = f"/data/uploads/{job_id}"
    frames_dir = os.path.join(job_dir, "frames")
    audio_path = os.path.join(job_dir, "audio.wav")

    # ── Editor scrub assets (filmstrip sprite + waveform peaks + faststart) ──
    # Kicked in the BACKGROUND at the very start of analysis. The coarse
    # sprite lands within seconds (editor filmstrip available immediately);
    # the disk-heavy passes (faststart remux, fine sprite scan, peaks) wait
    # for extraction's audio.wav so they never fight frame/audio extraction
    # for the same multi-GB file — see backend/services/editor_assets.py.
    # Best-effort; the /api/jobs/{id}/filmstrip.* endpoints lazily regenerate.
    async def _prep_editor_assets():
        from backend.services.editor_assets import prepare_editor_assets
        await prepare_editor_assets(video_path, job_dir, audio_path)
    try:
        _editor_prep_task = asyncio.get_running_loop().create_task(_prep_editor_assets())
        # Hold a reference so the fire-and-forget task isn't GC'd mid-run.
        _BACKGROUND_TASKS.add(_editor_prep_task)
        _editor_prep_task.add_done_callback(_BACKGROUND_TASKS.discard)
    except RuntimeError:
        pass

    # Snapshot before this run overwrites it — used to keep the Compute card
    # complete when resuming from an engine checkpoint (some rows can't be
    # rebuilt without a live engine / fresh extraction this run).
    _prior_compute_summary = getattr(job, "compute_summary", None) or {}

    # Record pipeline start time for ETA and total duration tracking
    _pipeline_start = _time.monotonic()
    _pipeline_start_iso = datetime.now(timezone.utc).isoformat()
    # Scope the process-wide OpenRouter token tally to THIS job so the cost
    # estimate captures every LLM call (translation, summary, SEO, clip judge),
    # not just the orchestrator's own providers. Jobs run sequentially here.
    try:
        from backend.services.providers.openrouter_provider import OpenRouterProvider
        OpenRouterProvider.reset_session()
    except Exception:
        pass
    await database.update_job_status(job_id, analysis_started_at=_pipeline_start_iso)

    # Create a cancel checker bound to this job
    def cancel_check():
        _check_cancelled(job_id)

    custom_prompts = load_prompts()
    orchestrator = AIOrchestrator(
        ws_broadcast=broadcast_ws,
        custom_prompts=custom_prompts,
        cancel_check=cancel_check,
    )

    # Expand the operator's series hint into a proper-noun roster and bias the
    # ASR with it, so mis-heard character/mecha names (e.g. "Sex Unique" for
    # Zechs) come out correct + consistent AT THE SOURCE. Fire it in the
    # background now — transcription doesn't start until after frame extraction
    # (~2 min in), so the one-shot LLM call is done long before Whisper reads
    # the cache. Fail-soft: no hint or any error ⇒ no roster ⇒ today's behavior.
    _series_hint_cfg = str(getattr(settings, "TRANSLATION_SERIES_HINT", "") or "").strip()
    if _series_hint_cfg and bool(getattr(settings, "CUSTOM_VOCABULARY_ENABLED", True)):
        try:
            from backend.services.canonical_names import expand_series_hint_to_names as _expand_roster

            async def _bg_series_roster():
                try:
                    await _expand_roster(
                        _series_hint_cfg, orchestrator, job_id=job_id,
                        model_override=_resolve_translation_model_override(orchestrator))
                except Exception as _e:
                    logger.debug("[%s] series roster expansion skipped: %s", job_id, _e)

            asyncio.get_running_loop().create_task(_bg_series_roster())
        except Exception as _e:
            logger.debug("[%s] series roster task not started: %s", job_id, _e)

    # ── Local editorial model (Offline primary + cloud key-limit fallback) ──
    # Point the Ollama provider at the best installed model that fits the GPU.
    # In Offline Mode it's the PRIMARY editorial AI; in cloud mode it's the
    # EDITORIAL_LOCAL_FALLBACK safety net (appended to editorial_provider_chain)
    # that finishes summary/SEO/polish/translation + the clip judge locally when
    # the cloud key is exhausted (the OpenRouter "Key limit exceeded" case),
    # instead of failing. Computed once and reused for the judge specs at clip
    # detection. Non-offline runs keep the user's dropdown picks as the primary.
    _local_editorial_models: list[str] = []
    _editorial_is_local = settings.resolve_ai_source("editorial") == "local"
    _editorial_local_fallback = bool(
        settings.EDITORIAL_LOCAL_FALLBACK and (settings.OLLAMA_HOST or "").strip())
    _ollama_offline = "ollama" in getattr(orchestrator, "_unreachable", ())
    if (_editorial_is_local or _editorial_local_fallback) and not _ollama_offline:
        try:
            from backend.services.local_models import select_local_editorial_models
            _local_editorial_models = await select_local_editorial_models(limit=2)
            if _local_editorial_models:
                _oll = orchestrator._providers.get("ollama")
                if _oll is not None and getattr(_oll, "_editorial_model", None) is not None:
                    _oll._editorial_model = _local_editorial_models[0]
                    _oll._summary_model = _local_editorial_models[0]
                logger.info(
                    "[%s] Local editorial model '%s' wired as %s (secondary '%s')",
                    job_id, _local_editorial_models[0],
                    "Offline primary" if _editorial_is_local else "cloud key-limit fallback",
                    _local_editorial_models[1] if len(_local_editorial_models) > 1 else "none",
                )
        except Exception as _ed_e:
            logger.debug("[%s] local editorial model select skipped: %s", job_id, _ed_e)

    # ── Pre-flight: validate AI models are reachable ──
    try:
        model_warnings = await orchestrator.validate_models(job_id)
        for w in model_warnings:
            logger.warning("[%s] Model validation: %s", job_id, w)
            # Surface the same warning to the Analysis page banner.
            # ``validate_models`` already prefixes its messages with
            # the warning glyph; normalize to the ``warn:`` prefix the
            # frontend banner expects.
            try:
                msg = w if w.lower().startswith(("warn:", "info:")) else f"warn: {w}"
                _record_pipeline_warning(job_id, msg)
            except Exception:
                pass
    except Exception as e:
        logger.warning("[%s] Model validation failed (non-fatal): %s", job_id, e)

    # ── Pre-flight: record device used for each accelerated stage ──
    # Surfaced on the Analysis page via JobResult.pipeline_warnings so
    # the user can verify "is GPU actually being used for THIS job"
    # without scraping logs. We deliberately produce an INFO-style
    # entry per accelerated stage; the UI tags it differently from
    # actual warnings.
    try:
        _device_lines: list[str] = []
        # Whisper (faster-whisper)
        try:
            from backend.services.compat_stubs import (
                _detect_cuda_available as _whisper_detect_cuda,
            )
            cuda_avail, cuda_count, gpu_name, _ = _whisper_detect_cuda()
            if settings.GPU_ACCELERATION_ENABLED and cuda_avail and cuda_count > 0:
                _device_lines.append(
                    f"info: Whisper will use GPU ({gpu_name or 'CUDA'})"
                )
            else:
                reason = ("disabled by GPU_ACCELERATION_ENABLED=false"
                          if not settings.GPU_ACCELERATION_ENABLED
                          else "no CUDA device detected")
                _device_lines.append(
                    f"info: Whisper will use CPU ({reason})"
                )
        except Exception as _werr:
            _device_lines.append(
                f"info: Whisper device probe failed: {str(_werr)[:120]}"
            )
        # YOLO / object detector
        try:
            from backend.services.compat_stubs import _resolve_yolo_device
            _device_lines.append(
                f"info: Object detector device = {_resolve_yolo_device()}"
            )
        except Exception:
            pass
        # Vision provider — cloud (OpenRouter / Gemini / etc.) doesn't
        # use the local GPU, so make that obvious instead of leaving
        # the user wondering why their RTX 4090 is idle during scene
        # analysis.
        try:
            chain = orchestrator._get_active_chain()
            vision_provider = next(
                (p.provider_name for p in chain if p.supports_vision), None
            )
            if vision_provider == "ollama":
                _device_lines.append(
                    "info: Vision provider = ollama (uses local GPU)"
                )
            elif vision_provider:
                _device_lines.append(
                    f"info: Vision provider = {vision_provider} (cloud — local GPU unused for scene analysis)"
                )
        except Exception:
            pass
        for line in _device_lines:
            _record_pipeline_warning(job_id, line)
    except Exception as e:
        logger.debug("[%s] Device probe skipped: %s", job_id, e)

    def _pipeline_elapsed():
        return _time.monotonic() - _pipeline_start

    _clips_phase_start = [0.0]  # mutable; set when clip detection starts
    # Scene analysis phase-local tracking for accurate ETA
    _scene_phase_start = [0.0]  # set when scene analysis begins
    _scene_recent_timestamps: list[float] = []  # timestamps of recent frame completions

    # Phase timing history — records (end_pct, elapsed_sec) for completed phases.
    # Used to estimate remaining phases more accurately than hardcoded constants.
    _phase_timings: dict[str, float] = {}  # phase_name → elapsed seconds
    _transcription_phase_start = [0.0]  # set when transcription begins

    # Last ETA value for smoothing (avoids jarring jumps)
    _last_eta_value = [0.0]
    _last_eta_time = [0.0]

    def _format_remaining(total_remaining: float) -> str:
        if total_remaining < 60:
            return f" — ~{int(total_remaining)}s remaining"
        m, s = divmod(int(total_remaining), 60)
        return f" — ~{m}m {s}s remaining"

    def _smooth_eta(raw_eta: float) -> float:
        """Smooth ETA to avoid jarring jumps between updates.

        Uses exponential moving average: new_eta = 0.3 * raw + 0.7 * prev.
        Resets if more than 30s have passed since last update (phase change).
        """
        now = _time.monotonic()
        prev = _last_eta_value[0]
        gap = now - _last_eta_time[0]

        if prev <= 0 or gap > 30:
            # First call or phase transition — use raw value
            _last_eta_value[0] = raw_eta
            _last_eta_time[0] = now
            return raw_eta

        # Exponential smoothing — heavily weight previous to reduce jitter
        smoothed = 0.3 * raw_eta + 0.7 * prev
        # Clamp: never increase by more than 20% in a single update
        if smoothed > prev * 1.2 and prev > 30:
            smoothed = prev * 1.05
        _last_eta_value[0] = smoothed
        _last_eta_time[0] = now
        return smoothed

    def _estimate_remaining_phases(current_phase: str) -> float:
        """Estimate time for phases after current_phase using actual timings.

        Phase order: extraction → transcription → scene_analysis → summary → clips → save
        Uses actual measured times for completed phases to estimate remaining ones.
        """
        vid_min = metadata["duration"] / 60 if metadata.get("duration") else 10

        # Rough per-phase estimates as fraction of video duration (minutes)
        # These are defaults; replaced by actual timings when available.
        _default_factors = {
            "extraction": 0.04,       # ~4% of video duration
            "transcription": 0.08,    # ~8% of video duration (GPU)
            "scene_analysis": 0.20,   # ~20% of video duration (Ollama)
            "summary": 0.03,          # ~3% of video duration
            "clips": 0.08,            # ~8% of video duration
            "save": 0.002,            # ~15s regardless
        }
        _phase_order = ["extraction", "transcription", "scene_analysis", "summary", "clips", "save"]

        # Find which phases are after current
        try:
            current_idx = _phase_order.index(current_phase)
        except ValueError:
            current_idx = len(_phase_order)

        remaining_secs = 0.0
        for phase_name in _phase_order[current_idx + 1:]:
            if phase_name in _phase_timings:
                # Use actual timing from a completed phase of similar cost
                remaining_secs += _phase_timings[phase_name]
            else:
                # Estimate from video duration
                remaining_secs += vid_min * 60 * _default_factors.get(phase_name, 0.05)

        return max(15, remaining_secs)

    def _pipeline_eta(current_pct):
        """Estimate remaining time based on progress.

        Uses phase-local estimation during scene analysis (15-62%) and clip
        detection (78-95%) to avoid nonsensical ETA drift from global rate.
        """
        if current_pct <= 2:
            return ""
        elapsed = _pipeline_elapsed()

        # During transcription (15-40% in sequential mode), use transcription-local ETA
        if 15 <= current_pct < 40 and _transcription_phase_start[0] > 0 and _scene_phase_start[0] == 0:
            trans_elapsed = _time.monotonic() - _transcription_phase_start[0]
            if trans_elapsed > 5:
                # Transcription maps to 15-40% range (25 points)
                trans_pct_done = current_pct - 15  # 0-25
                if trans_pct_done > 1:
                    trans_rate = trans_pct_done / trans_elapsed
                    trans_remaining = max(0, (40 - current_pct) / trans_rate)
                    # Add estimate for remaining phases
                    after_trans = _estimate_remaining_phases("transcription")
                    raw_eta = trans_remaining + after_trans
                    return _format_remaining(_smooth_eta(raw_eta))

        # During scene analysis (40-62% in sequential mode, or 15-62% concurrent),
        # use sliding window ETA
        if 15 < current_pct < 62 and _scene_phase_start[0] > 0:
            now = _time.monotonic()
            _scene_recent_timestamps.append(now)
            # Keep last 15 timestamps for sliding window average
            if len(_scene_recent_timestamps) > 15:
                _scene_recent_timestamps[:] = _scene_recent_timestamps[-15:]
            if len(_scene_recent_timestamps) >= 3:
                window = _scene_recent_timestamps
                recent_elapsed = window[-1] - window[0]
                recent_steps = len(window) - 1
                if recent_elapsed > 0:
                    recent_rate = recent_steps / recent_elapsed  # pct-steps per sec
                    # Map current_pct to remaining pct in scene phase
                    phase_remaining_pct = 62 - current_pct
                    # Estimate remaining using recent rate (steps map roughly to pct)
                    scene_remaining = phase_remaining_pct / max(0.001, recent_rate)
                    # Add estimate for remaining phases using actual timings
                    after_scenes = _estimate_remaining_phases("scene_analysis")
                    raw_eta = scene_remaining + after_scenes
                    return _format_remaining(_smooth_eta(raw_eta))

        # During summary (65-75%), use phase-local estimate
        if 65 <= current_pct < 75:
            phase_elapsed = elapsed - sum(_phase_timings.get(p, 0) for p in ["extraction", "transcription", "scene_analysis"])
            if phase_elapsed > 3:
                phase_pct = current_pct - 65  # 0-10
                if phase_pct > 0:
                    phase_rate = phase_pct / max(1, phase_elapsed)
                    summary_remaining = max(0, (75 - current_pct) / phase_rate)
                    after_summary = _estimate_remaining_phases("summary")
                    raw_eta = summary_remaining + after_summary
                    return _format_remaining(_smooth_eta(raw_eta))

        # During clip detection (78-95%), use phase-local ETA
        if 78 <= current_pct <= 95 and _clips_phase_start[0] > 0:
            phase_elapsed = _time.monotonic() - _clips_phase_start[0]
            phase_pct = current_pct - 78  # 0-17 within clip phase
            if phase_pct > 0 and phase_elapsed > 5:
                phase_rate = phase_pct / phase_elapsed
                phase_remaining = max(0, (95 - current_pct) / phase_rate)
                total_remaining = phase_remaining + 15  # ~15s for saving
            else:
                # Not enough data yet — rough estimate from video duration
                vid_min = metadata["duration"] / 60 if metadata.get("duration") else 10
                total_remaining = max(60, vid_min * 8)
            return _format_remaining(_smooth_eta(total_remaining))

        # Default: global pipeline rate (used for transitions, early stages)
        if elapsed <= 0:
            return ""
        rate = current_pct / elapsed
        if rate <= 0:
            return ""
        remaining = max(0, (100 - current_pct) / rate)
        return _format_remaining(_smooth_eta(remaining))

    # Step 1 — Video Metadata (0-5%)
    cancel_check()
    await _update_progress(job_id, JobStatus.EXTRACTING_FRAMES, 2, "Extracting video metadata...")
    logger.info("[%s] Pipeline started — video: %s", job_id, video_path)
    _log_gpu_memory(job_id, "pipeline start")

    # Surface GPU status to the live Processing Log (positive confirmation, not
    # just the CPU-fallback warning). This early broadcast can race the client's
    # WebSocket connect, so it's re-stated at the reframer stage below where the
    # page is reliably subscribed. A final "Ran on GPU" confirmation also follows
    # after analysis.
    try:
        await broadcast_ws(job_id, {"type": "compute_info", "message": _gpu_status_message()})
    except Exception:
        pass

    # ── GPU preflight: evict any Ollama models still resident in VRAM ──
    # On a low-VRAM card (GTX 1650 4 GB and similar) a stray Ollama
    # model from a previous run starves Whisper of inference workspace
    # and forces a CPU fallback that's 10-20× slower than realtime.
    # Ollama itself keeps running — models auto-reload on demand the
    # next time the editorial AI is invoked, so no restart is needed.
    try:
        from backend.services.gpu_preflight import ensure_gpu_free_before_analysis
        await ensure_gpu_free_before_analysis(job_id)
    except Exception as _pre_err:
        logger.warning("[%s] GPU preflight skipped (error: %s)", job_id, _pre_err)
    _vram_snapshot("analysis_start", job_id)
    async with _stage_timer(job_id, "metadata"):
        try:
            metadata = await asyncio.wait_for(
                get_video_metadata(video_path), timeout=_METADATA_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise RuntimeError(
                f"Video metadata extraction timed out after {_METADATA_TIMEOUT}s. "
                "The file may be corrupt or on slow storage."
            )
    # Backfill ``width``/``height`` from the legacy ``resolution``
    # string when the probe didn't expose them as first-class fields.
    # Without this, every consumer of ``metadata.get("width", 1920)``
    # silently defaults to 1920x1080 — breaking AutoFlip / reframe
    # pixel math for every non-FullHD source (4K, 720p, vertical
    # phone clips, etc.).
    # ── Early browser-preview build ──
    # Build the scrub-friendly preview proxy NOW (2s GOP + faststart, NVENC
    # when available) instead of lazily after analysis. The lazy path is
    # blocked while the job is analyzing (is_job_analyzing guard in
    # serve_file), which is exactly when the user opens the player — so
    # without this the editor scrubs against the raw long-GOP source for
    # the whole run. Fire-and-forget; failures just mean the lazy path
    # builds it later.
    try:
        from backend.services.browser_preview import ensure_browser_preview

        async def _early_preview(path=video_path, jid=job_id):
            try:
                out = await asyncio.to_thread(ensure_browser_preview, path)
                logger.info("[%s] Early browser preview ready: %s", jid,
                            os.path.basename(out) if out else "(source)")
            except Exception as _bp_err:
                logger.info("[%s] Early browser preview skipped: %s", jid, _bp_err)
        asyncio.create_task(_early_preview())
    except Exception:
        pass

    # ── Background source hash (off the critical path) ──
    # Starts now — while ffmpeg is about to stream the same bytes for frame +
    # audio extraction, so the page cache absorbs most of this read. Awaited
    # by the cache probe (re-analyze) and the post-extraction SHA persist;
    # exactly one full-file hash per run either way.
    _hash_task = _start_source_hash_task(job_id, video_path)

    if not metadata.get("width") or not metadata.get("height"):
        try:
            res = str(metadata.get("resolution") or "")
            if "x" in res:
                w_str, h_str = res.split("x", 1)
                _w = int("".join(ch for ch in w_str if ch.isdigit()) or 0)
                _h = int("".join(ch for ch in h_str if ch.isdigit()) or 0)
                if _w > 0 and _h > 0:
                    metadata["width"] = _w
                    metadata["height"] = _h
        except Exception:
            # Final safety net — leave the existing defaults in place
            # rather than crash the pipeline over a malformed string.
            pass
    await database.update_job_status(
        job_id,
        duration=metadata["duration"],
        resolution=metadata["resolution"],
        fps=metadata["fps"],
        file_size_mb=metadata["file_size_mb"],
    )
    dur_fmt = f"{int(metadata['duration'] // 60)}:{int(metadata['duration'] % 60):02d}"
    res = metadata.get("resolution", "?")
    fps_val = metadata.get("fps", 0)
    mb = metadata.get("file_size_mb", 0)

    # Duration tier system — auto-adjusts pipeline based on video length
    from backend.config import get_duration_tier, apply_ollama_overrides
    vid_minutes = metadata["duration"] / 60
    tier = get_duration_tier(metadata["duration"])

    # Detect if Ollama is the primary provider
    _active_chain = orchestrator._get_active_chain()
    _primary_provider = _active_chain[0] if _active_chain else None
    is_ollama_primary = _primary_provider and _primary_provider.provider_name == "ollama"

    if is_ollama_primary:
        # A high-VRAM remote Companion GPU can run vision windows concurrently —
        # pass its VRAM so the overrides don't throttle it to the on-server card's
        # one-at-a-time pace. 0 when the primary Ollama host is the local card.
        _remote_vram_gb = 0.0
        try:
            from backend.services import ollama_registry as _oreg
            _ph = _oreg.primary_host()
            if _ph is not None and not _oreg.is_local_gpu_host(_ph.url) \
                    and getattr(_ph, "vram_total_mb", 0):
                _remote_vram_gb = float(_ph.vram_total_mb) / 1024.0
        except Exception:
            _remote_vram_gb = 0.0
        tier = apply_ollama_overrides(tier, is_ollama=True, remote_vram_gb=_remote_vram_gb)
        logger.info(
            "[%s] Ollama is primary provider — applying overrides: "
            "window=%ds, timeout=%ds, summary=%s, vision_concurrency=%d (remote GPU %.1f GB)",
            job_id, tier.window_duration, tier.per_call_timeout_base, tier.summary_strategy,
            tier.vision_batch_concurrency, _remote_vram_gb,
        )
        # Warm up models to detect capabilities and VRAM constraints.
        # LOCAL card: block, then immediately unload so Whisper gets
        # exclusive GPU access (models reload at scene analysis).
        # REMOTE (Companion) primary: the warmed models sit on another
        # box's GPU and nothing here competes with them — run the warmup
        # in the BACKGROUND so it never delays extraction (the blocking
        # warmup+unload dance cost 30-77 s of critical path for zero
        # local-VRAM benefit).
        _ollama_local = True
        _whisper_remote = False
        try:
            from backend.services import ollama_registry as _oreg
            _ollama_local = _oreg.is_local_gpu_host(_oreg.primary_url())
        except Exception:
            pass
        try:
            from backend.services import reframer_audio as _ra
            _whisper_remote = _ra.remote_whisper_configured()
        except Exception:
            pass
        if not _ollama_local:
            async def _bg_warmup():
                try:
                    await asyncio.wait_for(_primary_provider.warmup(), timeout=60)
                    if hasattr(_primary_provider, 'log_gpu_status'):
                        await _primary_provider.log_gpu_status()
                except Exception as _w_e:
                    logger.info(
                        "[%s] Background Ollama warmup skipped (models will "
                        "load lazily): %s", job_id, _w_e)
            try:
                _warm_task = asyncio.get_running_loop().create_task(_bg_warmup())
                _BACKGROUND_TASKS.add(_warm_task)
                _warm_task.add_done_callback(_BACKGROUND_TASKS.discard)
                logger.info(
                    "[%s] Remote Ollama primary — model warmup runs in the "
                    "background (not blocking extraction)", job_id)
            except RuntimeError:
                pass
        else:
            try:
                await _update_progress(job_id, JobStatus.EXTRACTING_FRAMES, 3, "Warming up local AI models...")
                await asyncio.wait_for(_primary_provider.warmup(), timeout=60)
                # Log GPU status after warmup for diagnostics
                if hasattr(_primary_provider, 'log_gpu_status'):
                    await _primary_provider.log_gpu_status()
            except asyncio.TimeoutError:
                logger.warning("[%s] Ollama warmup timed out after 60s — skipping (models will load lazily)", job_id)
            except Exception as e:
                logger.warning("[%s] Ollama warmup failed (non-fatal): %s", job_id, e)

        # ── Critical: free GPU for Whisper ──
        # warmup() loaded Ollama models (qwen2.5:3b = 2.3GB) onto the GPU.
        # On a 4GB GPU, this leaves only ~1.5GB for Whisper → silent OOM.
        # Unload now — models reload when pipeline reaches scene analysis.
        #
        # ONLY when Ollama shares the LOCAL card AND Whisper runs locally.
        # With a paired Companion primary, the warmed models sit on the
        # Companion's GPU — unloading them frees nothing here and forces a
        # cold reload at scene analysis. With remote Whisper, the local card
        # doesn't need freeing at all.
        if _ollama_local and not _whisper_remote:
            try:
                await _update_progress(job_id, JobStatus.EXTRACTING_FRAMES, 4, "Freeing GPU for transcription...")
                await asyncio.wait_for(_primary_provider.unload_models(), timeout=15)
                logger.info("[%s] Ollama models unloaded after warmup — GPU freed for Whisper", job_id)
                await asyncio.sleep(2)  # Let CUDA driver reclaim across containers
            except asyncio.TimeoutError:
                logger.warning("[%s] Ollama model unload timed out after 15s — proceeding anyway", job_id)
            except Exception as e:
                logger.warning("[%s] Failed to unload Ollama after warmup: %s", job_id, e)
        else:
            logger.info(
                "[%s] Skipping post-warmup unload — %s; warmed models stay resident",
                job_id,
                "Ollama runs on a remote GPU (Companion)" if not _ollama_local
                else "Whisper transcription is remote",
            )

    logger.info(
        "[%s] Duration tier: %s (%.1f min) — frame_rate=%ds, summary=%s, "
        "window=%ds, max_clips=%d, max_gaps=%d, ollama=%s",
        job_id, tier.name, vid_minutes, tier.frame_sample_rate,
        tier.summary_strategy, tier.window_duration,
        tier.max_clip_candidates, tier.max_gaps_pass2, is_ollama_primary,
    )

    # Adaptive timeouts based on video duration + provider type + tier
    _EXTRACTION_TIMEOUT = max(600, int(vid_minutes * 60))
    if is_ollama_primary:
        est_windows = max(1, int(metadata["duration"] / tier.window_duration)) if tier.window_duration > 0 else 1
        # Ollama timeouts: generous because local inference is slow but reliable
        _SUMMARY_CLIP_TIMEOUT = max(
            1800,  # Minimum 30 minutes for any video
            est_windows * tier.per_call_timeout_base + 900
        )
        _B64_ENCODE_TIMEOUT = max(300, int(vid_minutes * 10))
        # Parent timeout for transcription+scene: scale with video length.
        # GPU Whisper runs ~10-30x real-time, but CPU fallback (int8 small)
        # can be ~0.5-1x real-time. Use generous multiplier to avoid killing
        # long transcriptions that fell back to CPU.
        _trans_scene_timeout = max(
            1800,  # Minimum 30 minutes
            int(vid_minutes * 150)  # ~2.5min per min of video (covers CPU fallback + vision)
        )
        logger.info(
            "[%s] Ollama-scaled timeouts: extraction=%ds, summary_clip=%ds, "
            "trans_scene=%ds, b64=%ds (%d est. windows, %.1f min video)",
            job_id, _EXTRACTION_TIMEOUT, _SUMMARY_CLIP_TIMEOUT,
            _trans_scene_timeout, _B64_ENCODE_TIMEOUT, est_windows, vid_minutes,
        )
    else:
        _SUMMARY_CLIP_TIMEOUT = max(900, int(vid_minutes * 120))
        _B64_ENCODE_TIMEOUT = max(300, int(vid_minutes * 10))
        # Scale generously to handle CPU Whisper fallback (0.5-1x real-time)
        _trans_scene_timeout = max(3600, int(vid_minutes * 300))
    logger.info(
        "[%s] Adaptive timeouts: extraction=%ds, summary_clip=%ds, b64=%ds (%.1f min video)",
        job_id, _EXTRACTION_TIMEOUT, _SUMMARY_CLIP_TIMEOUT, _B64_ENCODE_TIMEOUT, vid_minutes,
    )

    codec_label = metadata.get("codec_name", "unknown")
    pix_fmt_label = metadata.get("pix_fmt", "")
    codec_info = f" [{codec_label}]" if codec_label else ""
    if pix_fmt_label and pix_fmt_label not in ("yuv420p", "yuvj420p"):
        codec_info += f" ({pix_fmt_label})"
    await _update_progress(
        job_id, JobStatus.EXTRACTING_FRAMES, 5,
        f"Metadata extracted — {res} @ {fps_val}fps, {dur_fmt} duration, {mb:.1f}MB{codec_info}",
    )

    # Disk space pre-check — estimate needed space from video metadata
    disk_usage = shutil.disk_usage("/data")
    # Estimate: audio WAV ~1.8MB/min + frames ~3MB + overhead
    estimated_need_mb = max(50, metadata.get("file_size_mb", 100) * 0.3)
    if disk_usage.free < estimated_need_mb * 1024 * 1024:
        raise RuntimeError(
            f"Insufficient disk space: {disk_usage.free // (1024*1024)}MB free, "
            f"estimated {int(estimated_need_mb)}MB needed. "
            f"Please free space on the /data volume."
        )

    # Broadcast GPU info early so user can see what hardware is available
    try:
        from backend.services.clip_exporter import detect_gpu_capabilities, get_encoder_label
        _gpu = detect_gpu_capabilities()
        _gpu_parts = []
        _remote_whisper = _remote_whisper_label()
        if _remote_whisper:
            # Transcription is offloaded to the paired Companion GPU — don't
            # claim the local card runs Whisper.
            _gpu_parts.append(f"Whisper: remote ({_remote_whisper})")
        elif _gpu.get("cuda_available"):
            _gpu_parts.append(f"Whisper: CUDA ({_gpu.get('gpu_name', 'GPU')})")
        else:
            # Check if GPU is detected but CUDA isn't available
            _gpu_name = _gpu.get("gpu_name", "")
            if _gpu_name and _gpu_name != "None (CPU only)":
                _gpu_parts.append(f"Whisper: CPU (GPU detected: {_gpu_name} — CUDA runtime not available)")
            else:
                _gpu_parts.append("Whisper: CPU")
        _enc_label = get_encoder_label()
        _gpu_parts.append(f"Encoding: {_enc_label}")
        # Add issues hint if GPU detected but encoder fell back to CPU
        _gpu_issues = _gpu.get("gpu_issues", [])
        if _gpu_issues:
            _gpu_parts.append("(GPU passthrough incomplete — check Settings > Advanced)")
        await broadcast_ws(job_id, {
            "type": "status",
            "status": "processing",
            "progress": 5,
            "message": f"Hardware — {' | '.join(_gpu_parts)}",
            "stage_id": "metadata",
            "stage_label": "Video Metadata",
            "stage_pct": 100,
            "stage_start": 2,
            "stage_end": 5,
        })
    except Exception:
        pass  # Non-critical — don't break pipeline if GPU detection fails

    # Step 2 — Frame + Audio Extraction in parallel (5-15%)
    cancel_check()
    file_mb = metadata.get("file_size_mb", 0)
    duration_min = round(metadata["duration"] / 60, 1)
    size_note = f" ({file_mb:.0f}MB, {duration_min}min)" if file_mb > 50 else ""
    await _update_progress(
        job_id, JobStatus.EXTRACTING_FRAMES, 8,
        f"Extracting frames + audio{size_note}...",
    )

    # Estimate total frames for progress scaling
    _est_frame_rate = settings.FRAME_SAMPLE_RATE
    _est_total_frames = max(50, int(metadata["duration"] / _est_frame_rate)) if metadata["duration"] > 0 else 100

    # Frame + audio extraction interleave their updates in the same 8-14%
    # band but track DIFFERENT completions, so the bar visibly jumped
    # backwards (audio at 13% → next frame message at 8%). Share one
    # forward-only floor: messages alternate freely, percent never regresses.
    _extract_pct_floor = [8]

    async def _frame_progress(frames_so_far: int):
        extraction_pct = min(1.0, frames_so_far / _est_total_frames)
        pct = 8 + int(extraction_pct * 6)  # 8% to 14%
        pct = max(pct, _extract_pct_floor[0])
        _extract_pct_floor[0] = pct
        await _update_progress(
            job_id, JobStatus.EXTRACTING_FRAMES, pct,
            f"Extracted {frames_so_far} frames so far{size_note}...",
        )

    async def _audio_progress(fraction: float):
        # Audio extraction runs CONCURRENTLY with frame extraction and is the
        # long pole on long videos (afftdn/loudnorm are CPU-bound). GPU frame
        # extraction finishes first, so without this the UI froze on the last
        # "Extracted N frames" message while ffmpeg ground on — looking stuck
        # at the next step (faces) with no VRAM in use. Reporting live audio
        # progress keeps the message accurate and resets the stuck-timer.
        f = max(0.0, min(1.0, fraction))
        pct = 8 + int(f * 6)  # same 8-14% band as frames
        pct = max(pct, _extract_pct_floor[0])
        _extract_pct_floor[0] = pct
        await _update_progress(
            job_id, JobStatus.EXTRACTING_FRAMES, pct,
            f"Preconditioning audio for transcription… ({int(f * 100)}%)",
        )

    # ── Re-analyze cache: if frames + audio already exist on disk AND
    #    the source SHA-256 matches what's recorded on the job, skip
    #    the (expensive) re-extract. Saves 30–60% of total wall time
    #    on iterative re-analysis runs (clip tuning loops).
    #
    # Disable with CLIPAI_FORCE_REEXTRACT=1.
    _force_reextract = os.environ.get("CLIPAI_FORCE_REEXTRACT", "").lower() in ("1", "true", "yes")
    # Tracked across both extraction branches so the engine checkpoint (saved
    # after the reframer stage) can key on the exact source bytes. On a cache
    # hit this is already the matched SHA; on a fresh extract it's filled in
    # once hashing succeeds below.
    _source_sha256_local = getattr(job, "source_sha256", "") or ""
    from backend.services.pipeline_helpers import build_precondition_filters
    _audio_filters = build_precondition_filters(
        settings.WHISPER_AUDIO_PRECONDITION, metadata["duration"],
        settings.WHISPER_PRECONDITION_DENOISE_MAX_MIN,
        settings.WHISPER_PRECONDITION_NORMALIZER) or "raw"
    cached_extraction = None
    if not _force_reextract:
        try:
            _expected_sha = getattr(job, "source_sha256", "") or ""
            # Only a re-analyze (recorded SHA present) needs the digest to
            # compare — await the background hash there. A fresh upload skips
            # straight to extraction while the hash keeps running alongside.
            _probe_sha = None
            if _expected_sha:
                _probe_sha = await _await_source_hash(job_id, _hash_task, video_path)
            cached_extraction = await _maybe_use_cached_extraction(
                job_id=job_id,
                video_path=video_path,
                frames_dir=frames_dir,
                audio_path=audio_path,
                expected_sha=_expected_sha,
                precomputed_sha=_probe_sha,
                audio_filters=_audio_filters,
            )
        except Exception as _ce:
            logger.info("[%s] Cache probe failed (%s); falling back to fresh extract", job_id, _ce)

    # ── Optimization #4: overlap frame+audio extraction with the perceive
    #    stage. The reframer reads the video DIRECTLY (it consumes neither the
    #    extracted `frames` nor `audio_path` — those feed clip detection AFTER
    #    perceive), so a fresh extraction can run CONCURRENTLY with the long
    #    perceive pass instead of blocking before it. Frame-identical: the same
    #    extraction, just awaited later (before its first consumer). Progress is
    #    suppressed during the overlap so it doesn't fight the perceive bar.
    #    Cached hits stay synchronous (they're instant), and a resumed run skips
    #    extraction entirely. Disable with PIPELINE_OVERLAP_EXTRACTION=0.
    _extract_task = None

    async def _fresh_extract(suppress_progress: bool):
        nonlocal _source_sha256_local
        _fp = None if suppress_progress else _frame_progress
        _ap = None if suppress_progress else _audio_progress
        async with _stage_timer(job_id, "frame+audio extraction"):
            try:
                extraction_result, _ = await asyncio.wait_for(
                    asyncio.gather(
                        extract_frames(
                            video_path, frames_dir,
                            cancel_check=cancel_check, progress_callback=_fp,
                            video_duration=metadata["duration"],
                            video_codec=metadata.get("codec_name", ""),
                        ),
                        extract_audio(
                            video_path, audio_path,
                            cancel_check=cancel_check,
                            precondition=bool(getattr(settings, "WHISPER_AUDIO_PRECONDITION", True)),
                            video_duration=metadata["duration"],
                            progress_callback=_ap,
                        ),
                    ),
                    timeout=_EXTRACTION_TIMEOUT,
                )
                _frames, _scene_cuts = extraction_result
            except asyncio.TimeoutError:
                logger.error("[%s] Frame+audio extraction timed out after %ds", job_id, _EXTRACTION_TIMEOUT)
                raise RuntimeError(
                    f"Frame and audio extraction timed out after {_EXTRACTION_TIMEOUT // 60} minutes. "
                    "The video file may be very large or the container is under heavy load."
                )
        # Persist a tiny sidecar manifest so future cache hits can reconstruct
        # frame timestamps + scene cuts without ffprobe / ffmpeg re-runs.
        try:
            _write_extraction_manifest(frames_dir, _frames, _scene_cuts, _audio_filters)
        except Exception:
            pass
        # Persist the source SHA so re-analyze runs can skip re-extracting.
        try:
            _sha = await _await_source_hash(job_id, _hash_task, video_path)
            if _sha:
                await database.update_job_status(job_id, source_sha256=_sha)
                _source_sha256_local = _sha
        except Exception as _he:
            logger.info("[%s] source hash failed (%s); cache disabled for next run", job_id, _he)
        # Store scene cut timestamps for shot-boundary-aware tracking.
        if _scene_cuts:
            await database.update_job_status(job_id, scene_cut_timestamps=_scene_cuts)
            logger.info("[%s] Stored %d scene cut timestamps for tracking", job_id, len(_scene_cuts))
        return _frames, _scene_cuts

    if cached_extraction is not None:
        frames, scene_cut_timestamps = cached_extraction
        async with _stage_timer(job_id, "frame+audio extraction (cached)"):
            logger.info(
                "[%s] Re-using cached extraction: %d frames, %s audio (SHA matched)",
                job_id, len(frames),
                "with" if os.path.isfile(audio_path) else "missing",
            )
            await _update_progress(
                job_id, JobStatus.EXTRACTING_FRAMES, 14,
                f"Re-using cached extraction — {len(frames)} frames (SHA matched)",
            )
            _record_pipeline_warning(
                job_id,
                "Re-used cached frames + audio (re-analyze without source change)",
            )
        if scene_cut_timestamps:
            await database.update_job_status(job_id, scene_cut_timestamps=scene_cut_timestamps)
    else:
        # An older audio.wav remains visible until the atomic replacement.
        # In that case finish extraction before allowing any reader to reuse it.
        _overlap_extract = (bool(getattr(settings, "PIPELINE_OVERLAP_EXTRACTION", True))
                            and not os.path.isfile(audio_path))
        if _overlap_extract:
            # Kick it off now; it runs while vocal-sep + perceive execute and is
            # joined just before the first consumer (clip detection).
            _extract_task = asyncio.create_task(_fresh_extract(suppress_progress=True))
            frames, scene_cut_timestamps = [], []
            logger.info(
                "[%s] Frame+audio extraction started CONCURRENTLY with the perceive "
                "stage (joined before clip detection)", job_id)
        else:
            frames, scene_cut_timestamps = await _fresh_extract(suppress_progress=False)

    total_frames = len(frames)

    # ═══════════════════════════════════════════════════════════════════
    #  ENGINE — ReframeEngine (Perceiver → Planner → Smoother) → Bridge
    # ═══════════════════════════════════════════════════════════════════
    # The reframer engine replaces the legacy face-detection / transcription /
    # camera-solver / clip-scoring stack. ReframeEngine.analyze() runs the
    # full perceive→classify→decide→smooth pipeline; transcription (Whisper)
    # happens inside the Perceiver. The bridge then maps its output onto the
    # Fez RenderPlan / SceneDescription / TranscriptSegment / ClipCandidate
    # contracts the React frontend consumes.
    cancel_check()

    source_width = int(metadata.get("width", 1920) or 1920)
    source_height = int(metadata.get("height", 1080) or 1080)
    video_duration = float(metadata.get("duration", 0.0) or 0.0)
    video_fps = float(metadata.get("fps", 30.0) or 30.0)

    from backend.services.reframer_engine import ReframeEngine
    from backend.services.reframer_bridge import (
        to_fez_render_plan, to_fez_scenes, to_fez_transcript, to_fez_clips,
        to_fez_subject_track, serialize_detection_overlay,
    )

    _log_gpu_memory(job_id, "pre-reframer")
    _loop = asyncio.get_running_loop()
    _perceive_t0 = _time.monotonic()

    def _fmt_eta(secs: float) -> str:
        secs = int(max(0, secs))
        if secs >= 3600:
            return f"{secs // 3600}h {(secs % 3600) // 60}m"
        if secs >= 60:
            return f"{secs // 60}m {secs % 60}s"
        return f"{secs}s"

    _engine_phase = ['faces']  # mutable cell: 'faces' | 'whisper_pending' | 'whisper'
    _whisper_t0 = [0.0]
    _last_emitted_pct = [15]   # monotonic floor for the ANALYZING_SCENES band
    _hint_latch = ['']         # last phase hint seen ('transcript_refine'/'diarization')

    def _engine_progress(*pargs):
        """Thread-safe progress relay from the (blocking) reframer engine.

        The Perceiver reports a 0.0-1.0 fraction; map it onto 15-58% of the
        overall pipeline bar, derive an ETA from the observed rate, and
        schedule the async update on the event loop.

        A second positional arg is an optional PHASE HINT emitted at the
        sub-stages that used to go dark for minutes (post-transcribe
        refinement, speaker diarization). With a hint we label the bar and
        the heartbeat with the real work instead of leaving a stale
        "transcription — Xm elapsed" (or worse, "scene analysis") on screen
        through an 8-minute diarization pass.
        """
        frac = 0.0
        if pargs:
            try:
                frac = float(pargs[0])
            except (TypeError, ValueError):
                frac = 0.0
        if frac > 1.5:          # tolerate a 0-100 percentage just in case
            frac /= 100.0
        frac = max(0.0, min(1.0, frac))
        hint = str(pargs[1]) if len(pargs) > 1 and pargs[1] else ""

        # Transcription lifecycle events → visible Processing Log steps.
        # These used to live only in the server log ([AUDIO] lines), so the
        # frontend showed the WHISPER stage flip past in seconds with no
        # evidence transcription ran — indistinguishable from the run where
        # it genuinely produced nothing. Broadcast-only (no % write), so the
        # concurrent face-percent flow can't go backwards.
        if hint.startswith('txn_'):
            if hint == 'txn_started':
                _ev = "Whisper transcription started (runs concurrently with face detection)"
            elif hint.startswith('txn_done:'):
                _p = (hint.split(':') + ["", "", ""])[1:4]
                _ev = f"✓ Transcription complete — {_p[0]} segments"
                if _p[1]:
                    _ev += f" [{_p[1]}]"
                if _p[2]:
                    _ev += f", {_p[2]}% speech coverage"
            else:   # txn_failed / txn_deferred
                _ev = ("⚠ Remote transcription did not return a usable "
                       "transcript — falling back")
            try:
                asyncio.run_coroutine_threadsafe(
                    broadcast_ws(job_id, {"type": "status", "message": _ev}),
                    _loop,
                )
            except Exception:
                pass
            return

        pct_int = None
        msg = ""
        hb_label = ""
        if hint == 'transcript_refine':
            pct_int = 56
            msg = "Refining transcript (redecode + gap-fill + alignment)..."
            hb_label = "transcript refinement"
            _engine_phase[0] = 'whisper'   # % framework: transcription band done
            _hint_latch[0] = hint
        elif hint == 'diarization':
            pct_int = 57
            msg = "Speaker diarization + voice matching..."
            hb_label = "speaker diarization"
            _hint_latch[0] = hint
        elif _hint_latch[0]:
            # A plain-fraction callback AFTER a phase hint is the gap-fill /
            # redecode pass re-reporting audio time — rendering it as
            # "Transcribing audio with Whisper (100%)" six minutes into
            # refinement (observed) reads as the pipeline going backwards.
            # Keep the latched phase's message instead.
            if _hint_latch[0] == 'diarization':
                pct_int = 57
                msg = "Speaker diarization + voice matching..."
                hb_label = "speaker diarization"
            else:
                pct_int = 56
                msg = "Refining transcript (redecode + gap-fill + alignment)..."
                hb_label = "transcript refinement"
        else:
            # Phase detection: face detection reports 0→1, then Whisper
            # restarts from 0. Detect the restart by watching for frac≥1
            # then a new call with frac<0.5.
            if _engine_phase[0] == 'faces' and frac >= 0.999:
                _engine_phase[0] = 'whisper_pending'
            elif _engine_phase[0] == 'whisper_pending' and frac < 0.5:
                _engine_phase[0] = 'whisper'
                _whisper_t0[0] = _time.monotonic()

            phase = _engine_phase[0]
            elapsed = _time.monotonic() - _perceive_t0

            # ``hb_label`` names the actual sub-phase so the heartbeat (which
            # fires during the long stretches where the % stalls — e.g.
            # Whisper's post-VAD merge) reads "Still processing...
            # (transcription — Xm)" instead of the misleading "scene analysis".
            if phase == 'faces':
                pct_int = int(15 + frac * 27)  # 15% → 42%
                pct_int = max(15, min(42, pct_int))
                msg = f"Detecting faces + motion analysis ({int(frac * 100)}%)"
                hb_label = "face + motion detection"
                if frac >= 0.02 and elapsed > 15:
                    eta = elapsed * (1.0 - frac) / max(frac, 0.01)
                    msg += f" — {_fmt_eta(eta)} left"
            elif phase == 'whisper_pending':
                pct_int = 42
                msg = "Releasing face detection models — freeing GPU for Whisper..."
                hb_label = "transcription"
            else:  # whisper
                pct_int = int(42 + frac * 14)  # 42% → 56%
                pct_int = max(42, min(56, pct_int))
                w_elapsed = _time.monotonic() - _whisper_t0[0]
                msg = f"Transcribing audio with Whisper ({int(frac * 100)}%)"
                hb_label = "transcription"
                if frac >= 0.02 and w_elapsed > 5:
                    eta = w_elapsed * (1.0 - frac) / max(frac, 0.01)
                    msg += f" — {_fmt_eta(eta)} left"

        # Forward-only: interleaved callbacks (concurrent audio precondition
        # vs face sampling; a late straggler after a phase flip) used to make
        # the bar jump BACKWARDS in the activity log. Clamp to the highest
        # percent already shown; the message still updates so sub-phase text
        # stays truthful.
        pct_int = max(int(pct_int), _last_emitted_pct[0])
        _last_emitted_pct[0] = pct_int

        try:
            asyncio.run_coroutine_threadsafe(
                _update_progress(
                    job_id, JobStatus.ANALYZING_SCENES, pct_int, msg,
                    heartbeat_label=hb_label,
                ),
                _loop,
            )
        except Exception:
            pass  # progress is best-effort — never break analysis over it

    # Adaptive sampling — the Perceiver's face/motion cost scales linearly
    # with the number of frames it analyses (the dominant analysis cost on
    # long videos). Cap the total sample count so a long video stays
    # tractable; short videos keep the higher per-frame detail. The cap,
    # ceiling, and floor are all configurable so the face stage can be sped
    # up (fewer samples) without touching code. Defaults lowered from
    # 3600/5.0/2.0 to 1800/5.0/1.2 — roughly halving the face-detection time
    # on long videos with negligible reframing-accuracy loss.
    _max_samples = _adaptive_reframer_sample_cap(
        base_cap=max(300, int(getattr(settings, "REFRAMER_MAX_SAMPLES", 1200))),
        job_id=job_id,
    )
    _fps_ceiling = float(getattr(settings, "REFRAMER_SAMPLE_FPS", 5.0))
    _fps_floor = float(getattr(settings, "REFRAMER_MIN_SAMPLE_FPS", 1.2))
    # Cap-respecting sample rate — see resolve_sample_fps. The comfort floor
    # only raises the rate for shorter videos; it never blows past _max_samples
    # on long ones (which used to make face detection ~5x slower than intended).
    _sample_fps = resolve_sample_fps(
        video_duration,
        max_samples=_max_samples,
        fps_ceiling=_fps_ceiling,
        fps_floor=_fps_floor,
        abs_floor=float(getattr(settings, "REFRAMER_ABS_MIN_SAMPLE_FPS", 0.2)),
    )
    logger.info(
        "[%s] Reframer sample rate: %.2f fps (%.1f min video, ~%d samples, cap=%d)",
        job_id, _sample_fps, video_duration / 60.0,
        int(_sample_fps * video_duration) if video_duration > 0 else 0, _max_samples,
    )

    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 15,
        "Starting reframer analysis (faces, transcription, motion)...",
        heartbeat_label="face + motion detection",
    )

    # Re-state GPU status now that the page is reliably subscribed (the
    # pipeline-start broadcast can fire before the client's WebSocket connects,
    # dropping it). The reframer + Whisper are the long GPU stages just ahead.
    try:
        await broadcast_ws(job_id, {"type": "compute_info", "message": _gpu_status_message()})
    except Exception:
        pass

    # Second GPU preflight right before reframer/Whisper kicks in. The
    # analysis-start preflight already evicted Ollama; this catches
    # anything the frame-extraction stage may have leaked or the
    # editorial AI may have auto-loaded for a probe call.
    try:
        from backend.services.gpu_preflight import ensure_gpu_free_before_whisper
        await ensure_gpu_free_before_whisper(job_id)
    except Exception as _pre_err:
        logger.warning("[%s] pre-Whisper GPU preflight skipped: %s", job_id, _pre_err)
    _vram_snapshot("pre_whisper", job_id)

    # Per-job JSONL trace of every reframe decision. Lands next to
    # render_plan.json / detection_overlay.json so all the reframer
    # artifacts live together. The engine handles an empty path as
    # "tracing disabled" so callers that don't pass one continue to
    # work unchanged.
    _trace_path = os.path.join(job_dir, "reframe_trace.jsonl")
    # Thread the user-selected source language from the upload page into the
    # engine so Whisper transcribes with the chosen language instead of always
    # auto-detecting. Blank stays "auto" (auto-detect). The engine forwards
    # this to AudioIntelligence.transcribe(language=...), so the log will show
    # ``language=ja`` (or whatever was picked) rather than ``language=auto``.
    _engine_source_lang = (job.language or "auto").strip() or "auto"
    logger.info(
        "[%s] Reframer source language=%s, subtitle target=%s",
        job_id, _engine_source_lang, (job.subtitle_language or "").strip() or "(same as source)",
    )
    # ── Engine checkpoint probe (RESUME) ──
    # The reframer engine (face/motion detection + Whisper transcription +
    # planning) is the single most expensive stage. If a previous run got this
    # far and saved a checkpoint for THIS exact source + analysis config,
    # restore its perception + plan and skip straight to bridge → summary →
    # clips. This is what lets a failed/interrupted job "continue where it left
    # off" instead of re-detecting and re-transcribing from scratch. Bypass
    # with CLIPAI_FORCE_REANALYZE=1.
    # The signature MUST carry the source SHA or the checkpoint it stamps can
    # never be loaded (_signatures_match refuses empty SHAs) — the live run
    # logged "verify-after-save failed" because, with the extraction↔perceive
    # overlap, ``_source_sha256_local`` is only assigned when the extraction
    # task JOINS (after perceive), while this signature is built before it.
    # The background hash task itself finishes in seconds — await it directly.
    if not _source_sha256_local:
        try:
            _source_sha256_local = await _await_source_hash(
                job_id, _hash_task, video_path) or ""
        except Exception as _sig_sha_err:
            logger.info("[%s] source hash unavailable for checkpoint signature "
                        "(%s) — checkpointing disabled this run",
                        job_id, _sig_sha_err)
    _engine_ckpt_signature = pipeline_checkpoint.checkpoint_signature(
        source_sha=_source_sha256_local,
        source_language=_engine_source_lang,
        sample_fps=_sample_fps,
        aspect_ratio="9:16",
        vocal_sep_key=(
            f"{bool(getattr(settings, 'VOCAL_SEPARATION_ENABLED', False))}:"
            f"{getattr(settings, 'VOCAL_SEPARATION_MODEL', 'htdemucs')}"
        ),
        planner_fingerprint=(
            f"{_planner_fingerprint()};audio={_audio_filters};"
            f"tokens={settings.WHISPER_BATCHED_TIMESTAMPS};reuse={settings.PIPELINE_REUSE_JOB_AUDIO}"
        ),
        # Configured ASR model — switching Whisper models must invalidate the
        # saved transcript instead of silently reusing it on resume.
        asr_model=str(getattr(settings, "WHISPER_MODEL", "small") or "small"),
    )
    _force_reanalyze = os.environ.get(
        "CLIPAI_FORCE_REANALYZE", "").lower() in ("1", "true", "yes")
    _resumed_from_checkpoint = False
    engine = None
    reframer_plan = None
    perception = None
    # Only reuse a saved checkpoint when this is an actual resume of an
    # interrupted job. A fresh (user-initiated) run already cleared the
    # checkpoints above, and must re-detect + re-transcribe + re-translate.
    if resume and not _force_reanalyze:
        try:
            _ckpt = await pipeline_checkpoint.load_engine_checkpoint(
                job_id, signature=_engine_ckpt_signature)
        except Exception as _ckpt_probe_err:
            logger.info("[%s] checkpoint probe failed (%s); running engine fresh",
                        job_id, _ckpt_probe_err)
            _ckpt = None
        if _ckpt is not None:
            perception, reframer_plan, engine = _ckpt
            _resumed_from_checkpoint = True
            _record_pipeline_warning(
                job_id,
                "Resumed from a saved checkpoint — reused detection, "
                "transcription, and the reframe plan from a previous run.")
            try:
                await broadcast_ws(job_id, {
                    "type": "checkpoint",
                    "message": (
                        "Resumed from checkpoint — reused saved detection + "
                        "transcription (skipped re-analysis)."),
                })
            except Exception:
                pass
            await _update_progress(
                job_id, JobStatus.ANALYZING_SCENES, 56,
                "Resuming — reusing saved detection + transcription...")
            logger.info(
                "[%s] RESUME: restored engine checkpoint (%d transcript segs) — "
                "skipping detection + transcription", job_id,
                len(getattr(perception, "transcript_segments", None) or []))

    # ── Vocal separation (Demucs) before ASR ──
    # Isolate the vocal stem so dialogue buried under loud music/SFX (which the
    # VAD otherwise hears as no-speech and drops) gets transcribed. Runs here —
    # BEFORE the engine loads Whisper/YOLO — as a subprocess, so it gets the
    # whole GPU and frees it on exit. Any failure (not installed, OOM, codec)
    # returns None and the engine transcribes the raw audio unchanged.
    # Skipped entirely on a resumed run (the transcript is already restored).
    _vocals_path = None
    _vocals_future = None
    _vs_executor = None
    if not _resumed_from_checkpoint and getattr(settings, "VOCAL_SEPARATION_ENABLED", False):
        try:
            from backend.services.vocal_separator import separate_vocals, is_available
            if is_available():
                _vs_kwargs = dict(
                    model=getattr(settings, "VOCAL_SEPARATION_MODEL", "htdemucs"),
                    device=getattr(settings, "VOCAL_SEPARATION_DEVICE", "auto"),
                    segment=int(getattr(settings, "VOCAL_SEPARATION_SEGMENT", 7)),
                    timeout=int(getattr(settings, "VOCAL_SEPARATION_TIMEOUT", 1800)),
                )
                # Concurrency (audit Phase 5.5): Demucs and the visual
                # perception pass use different resources most of the run,
                # so overlap them — the perceiver blocks on the future only
                # when it reaches transcription. Gated to GPUs with >=6 GB
                # total VRAM: on a 4 GB card Demucs-on-GPU + YOLO-on-GPU
                # would fight for the budget, so small cards keep the
                # proven sequential order (whole GPU per stage).
                _vs_concurrent = bool(getattr(
                    settings, "VOCAL_SEPARATION_CONCURRENT", True))
                if _vs_concurrent:
                    try:
                        from backend.services.vram_ledger import _query_vram
                        _vram = _query_vram()
                        if _vram is not None and _vram[1] < 6000:
                            _vs_concurrent = False
                    except Exception:
                        _vs_concurrent = False
                if _vs_concurrent:
                    import concurrent.futures as _cf
                    _vs_executor = _cf.ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="vocal-sep")
                    _vocals_future = _vs_executor.submit(
                        separate_vocals, video_path,
                        os.path.join(job_dir, "demucs"), **_vs_kwargs)
                    logger.info(
                        "[%s] Vocal separation started CONCURRENT with "
                        "perception (GPU has headroom)", job_id)
                else:
                    async with _stage_timer(job_id, "vocal_separation"):
                        _vocals_path = await asyncio.to_thread(
                            separate_vocals, video_path,
                            os.path.join(job_dir, "demucs"), **_vs_kwargs)
                    logger.info(
                        "[%s] Vocal separation: %s", job_id,
                        f"transcribing isolated vocals ({os.path.basename(_vocals_path)})"
                        if _vocals_path else "no output — transcribing full audio",
                    )
            else:
                logger.info(
                    "[%s] VOCAL_SEPARATION_ENABLED but demucs not installed "
                    "(pip install demucs) — transcribing full audio", job_id)
        except Exception as _vs_err:
            logger.warning(
                "[%s] Vocal separation failed (%s) — transcribing full audio",
                job_id, _vs_err)
            _vocals_path = None

    if _vocals_future is not None:
        _vs_timeout = int(getattr(settings, "VOCAL_SEPARATION_TIMEOUT", 1800)) + 120

        def _await_vocals():
            # Runs on the engine's worker thread right before transcription
            try:
                return _vocals_future.result(timeout=_vs_timeout)
            except Exception as _e:
                logger.warning(
                    "[%s] Concurrent vocal separation failed (%s) — "
                    "transcribing full audio", job_id, _e)
                return None
        _engine_stem = _await_vocals
    else:
        _engine_stem = _vocals_path


    # ── Transcript chain (runs exactly ONCE per job) ─────────────────────
    # to_fez → raw persist → speaker fusion → voiceprint → source-polish
    # gates → resegment → readability → music mark → dedup → readability
    # score. It consumes ONLY the transcript segments, the diarization
    # timeline and the detected language — all of which the perceiver's
    # concurrent Whisper+diarization threads finish MINUTES before the face
    # loop ends (observed: transcript ready at 17:18, faces done 17:28). The
    # early-overlap runner below executes this chain (and starts translation)
    # the moment those land; the main flow adopts the result only when the
    # engine's FINAL transcript fingerprint matches the early snapshot, else
    # it discards the early work and re-runs the chain inline — today's
    # proven serial order is always the fallback.
    async def _transcript_chain(_tc_segments, _tc_timeline, _tc_language,
                                quiet: bool = False) -> dict:
        import types as _shim_types
        perception = _shim_types.SimpleNamespace(
            transcript_segments=_tc_segments,
            speaker_timeline=_tc_timeline,
            detected_language=_tc_language,
        )
        # The transcript conversion is cheap and has NO dependency on the repair
        # or the plan — hoist it so the speaker-fusion + LLM polish chain below
        # can start immediately, OVERLAPPED with the repair + bridge work.
        transcript = await asyncio.to_thread(
            to_fez_transcript,
            perception.transcript_segments,
            getattr(perception, "speaker_timeline", None),
        )
        # Snapshot the RAW (unpolished) transcript now — before the LLM polish /
        # dedup / translation cleanup below rewrites ``transcript`` — so the UI
        # can offer both the polished and the raw Whisper output for download.
        if transcript:
            try:
                _raw_dicts = [
                    t.model_dump() if hasattr(t, "model_dump") else dict(t)
                    for t in transcript
                ]
                await database.update_job_status(job_id, raw_transcript=_raw_dicts)
            except Exception as _rt_err:
                logger.debug("[%s] could not save raw transcript: %s", job_id, _rt_err)

        # Loud, visible signal when transcription came back empty. Without a
        # transcript the pipeline silently skips subtitle translation AND produces
        # an empty summary ("no transcript was available") — so surface it as a job
        # warning + WS notice instead of letting the run look cleanly COMPLETE. The
        # usual cause is a transcription/audio-extraction failure (see the [AUDIO]
        # error in the logs), not a genuinely silent video.
        if not transcript:
            _record_pipeline_warning(
                job_id,
                "Transcription produced no segments — subtitle translation and the "
                "text summary were skipped. Check the audio track / [AUDIO] log lines.")
            logger.warning(
                "[%s] No transcript segments after analysis — translation + summary "
                "will be skipped (likely a transcription/audio-extraction failure).",
                job_id)
            try:
                await broadcast_ws(job_id, {
                    "type": "compute_warning",
                    "message": ("No speech transcript was produced — translation and "
                                "summary skipped. Check the source audio."),
                })
            except Exception:
                pass

        # Whisper's detected language — hoisted here so the critical-path polish
        # block below can pass it to the polisher (CJK-specific rules). It was
        # previously only assigned much later, which raised UnboundLocalError in
        # the polish try/except and silently disabled the LLM polish pass.
        # Normalize to ISO 639-1 ("japanese" → "ja"): the polisher's CJK rules,
        # the translator router and the auto-translate check all key on ISO codes.
        # (The perceiver normalizes too, but a checkpoint-restored perception from
        # an older run can still carry whisper.cpp's full language name.)
        from backend.services.language_codes import normalize_lang_code as _norm_lang
        _detected_lang = _norm_lang(getattr(perception, "detected_language", "") or "")

        # ── Will this job translate? (translate-then-polish decision) ──
        # When a translation pass will follow, we deliberately SKIP the heavy
        # source-language polish / resegmentation / readability reflow below and
        # leave that work for AFTER translation, so the LLM polishes the TARGET
        # language text (English) rather than the source (Japanese). Mirrors the
        # target/source resolution in _background_post_processing, including the
        # "auto-translate non-English → English when no explicit subtitle_language"
        # default, so the two decisions never disagree.
        _bg_target = (job.subtitle_language or "").strip().lower()
        _bg_source = (job.language or "").strip().lower() or _detected_lang.strip().lower()
        if not _bg_target and _bg_source and _bg_source not in ("en", "english"):
            _bg_target = "en"
        _will_translate = bool(_bg_target and _bg_target != _bg_source and transcript)
        logger.info(
            "[%s] Post-processing plan: source=%s target=%s → %s",
            job_id, _bg_source or "auto", _bg_target or "(none)",
            "translate-then-polish in target language" if _will_translate
            else "polish in source language (no translation)",
        )

        # ── Speaker fusion (Task 2): overlap voting + mid-segment splits +
        # word-level regrouping. Replaces to_fez_transcript's basic per-segment
        # majority vote with a proper diarization→transcript merge, so speaker
        # turns follow the diarization timeline instead of acoustic windows.
        # The mouth-motion heuristic remains the documented fallback: an empty
        # speaker_timeline leaves the transcript untouched.
        _speaker_timeline = getattr(perception, "speaker_timeline", None)
        if _speaker_timeline and transcript:
            try:
                from backend.services.speaker_fusion import assign_speakers_from_timeline
                from backend.services.reframer_bridge import _speaker_label_map
                _pre_fusion = len(transcript)
                _label_map = _speaker_label_map(_speaker_timeline)
                _fused = assign_speakers_from_timeline(
                    transcript, _speaker_timeline, label_map=_label_map,
                )
                transcript = [
                    f.model_dump() if hasattr(f, "model_dump") else dict(f)
                    for f in _fused
                ]
                logger.info(
                    "[%s] Speaker fusion: %d → %d segments (%d speakers)",
                    job_id, _pre_fusion, len(transcript), len(_label_map),
                )
            except Exception as _fusion_err:
                logger.warning(
                    "[%s] Speaker fusion failed (%s) — keeping basic attribution",
                    job_id, _fusion_err,
                )

        # ── Voiceprint matching (Task 3): auto-apply names learned in prior
        # jobs. No-ops gracefully when the pyannote embedding backend / HF_TOKEN
        # are absent — the per-job "Speaker N" labels simply stand.
        if _speaker_timeline and transcript:
            _vram_snapshot("pre_voiceprint", job_id)
            try:
                from backend.services.voiceprint_registry import apply_voiceprint_names
                from backend.services.reframer_bridge import _speaker_label_map
                transcript = apply_voiceprint_names(
                    transcript, _speaker_timeline, video_path,
                    label_map=_speaker_label_map(_speaker_timeline),
                )
            except Exception as _vp_err:
                logger.warning(
                    "[%s] Voiceprint matching skipped (%s)", job_id, _vp_err)

        # ── Synchronous transcript polish (BEFORE readability) ──
        # Without this, CJK content (Japanese narration, K-drama dialogue)
        # arrives as 30s blocks with zero 。 — the readability splitter falls
        # back to particle-boundary guesses. Running the LLM polisher first
        # gives the splitter actual sentence punctuation to break on, which
        # is the single biggest lever on transcript readability.
        _polished_in_critical_path = False
        if _will_translate:
            # Translate-then-polish: the heavy readability reflow runs in the TARGET
            # language after translation, so we don't spend an LLM pass punctuating
            # Japanese we're about to replace with English. BUT (Task 6) apply a
            # single light SOURCE cleanup (punctuation / casing / filler) first so
            # the translator works from clean input AND the shipped source
            # transcript reads cleanly — both benefit. Fail-soft + gated by
            # TRANSLATION_POLISH_SOURCE_FIRST; the full reflow still runs on the
            # translated text. When it applies, it COUNTS as the source polish
            # (_polished_in_critical_path=True): re-running the full multi-pass
            # loop on translation failure spent ~33 min changing <3% of cues.
            if (settings.AI_TRANSCRIPT_CORRECTION
                    and getattr(settings, "TRANSCRIPT_POLISHING_ENABLED", True)
                    and getattr(settings, "TRANSLATION_POLISH_SOURCE_FIRST", True)
                    and transcript):
                try:
                    cancel_check()
                    from backend.services.transcript_polisher import (
                        polish_source_before_translation,
                    )
                    _src_polished = await polish_source_before_translation(
                        transcript, orchestrator,
                        source_language=(_detected_lang or "").lower(), job_id=job_id,
                    )
                    if _src_polished and len(_src_polished) == len(transcript):
                        transcript = [
                            p.model_dump() if hasattr(p, "model_dump") else dict(p)
                            for p in _src_polished
                        ]
                        _polished_in_critical_path = True
                        logger.info(
                            "[%s] Light source-language polish applied before translation "
                            "(%d segments) — translator + shipped source both benefit",
                            job_id, len(transcript))
                except Exception as _sp_err:
                    logger.warning(
                        "[%s] Pre-translation source polish skipped (%s) — keeping raw "
                        "source", job_id, _sp_err)
            else:
                logger.info(
                    "[%s] Skipping source-language polish before translation "
                    "(disabled) — heavy polish runs on the translated text", job_id)
            logger.info(
                "[%s] Skipping source-language resegment + reflow "
                "(translation pending — heavy reflow runs on the translated text)",
                job_id,
            )
        elif (
            settings.AI_TRANSCRIPT_CORRECTION
            and getattr(settings, "TRANSCRIPT_POLISHING_ENABLED", True)
            and transcript
        ):
            try:
                cancel_check()
                if not quiet:
                    await _update_progress(
                        job_id, JobStatus.ANALYZING_SCENES, 60,
                        "Polishing transcript (punctuation + proper-noun fixes)...",
                        # Without this the heartbeat falls back to the STATUS
                        # label and narrates "scene analysis" for the many
                        # minutes the polish batches actually run (measured:
                        # 9 min mislabeled on a 42-batch en job).
                        heartbeat_label="transcript polish",
                    )
                # Pass Whisper's detected language so the polisher applies
                # CJK-specific rules (insert 。/、, smaller batches, no
                # filler removal) when appropriate.
                _correction_lang = (_detected_lang or "").lower()
                _polished_models, _polish_report = await _polish_transcript_loop(
                    job_id, transcript, orchestrator, _correction_lang,
                    model_override=_resolve_polish_model_override(orchestrator),
                )
                if _polished_models:
                    transcript = [
                        p.model_dump() if hasattr(p, "model_dump") else dict(p)
                        for p in _polished_models
                    ]
                    _polished_in_critical_path = True
                    logger.info(
                        "[%s] Critical-path polish complete: %d segments, readability %s",
                        job_id, len(transcript),
                        f"{_polish_report.get('score', 0):.1f}/100" if _polish_report else "(no score)",
                    )
            except Exception as _polish_err:
                logger.warning(
                    "[%s] Critical-path polish failed (%s) — falling back to raw transcript",
                    job_id, _polish_err,
                )

        # ── Sentence-aware resegmentation (Task 4) ──
        # Merge same-speaker neighbours then re-split at sentence boundaries
        # (using word timestamps), so the now-polished transcript breaks by
        # sentence rather than raw VAD window. Runs after speaker fusion +
        # polish (which adds the punctuation this relies on) and before the
        # readability pass, which enforces duration/CPS on the result. Skipped
        # when a translation will follow — resegmentation happens on the
        # translated English text instead (it relies on punctuation the
        # post-translation polish adds).
        if getattr(settings, "SENTENCE_SEGMENTATION_ENABLED", True) and transcript and not _will_translate:
            try:
                from backend.services.sentence_segmenter import resegment_by_sentence
                _pre_resegment = len(transcript)
                _reseg = resegment_by_sentence(transcript)
                transcript = [
                    t.model_dump() if hasattr(t, "model_dump") else dict(t)
                    for t in _reseg
                ]
                logger.info(
                    "[%s] Sentence resegmentation: %d → %d segments",
                    job_id, _pre_resegment, len(transcript),
                )
            except Exception as _reseg_err:
                logger.warning(
                    "[%s] Sentence resegmentation failed (%s) — keeping segments",
                    job_id, _reseg_err,
                )

        # ── Apply readability rules to the (now-polished) transcript ──
        # Whisper emits one segment per VAD-detected speech window, which on
        # dialogue-dense content (Japanese narration, podcasts) ends up as
        # 30 s blocks of un-broken text — unreadable as subtitles. Run the
        # Netflix/YouTube/TikTok-style enforcer here so the on-screen captions
        # and the transcript panel are both segmented to readable chunks
        # BEFORE translation runs. Translation later applies the enforcer
        # again on its own output to handle character-density changes
        # (CJK → English typically doubles segment length). Skipped when a
        # translation will follow — the reflow runs on the translated English
        # text (post-translation) instead, so we don't reflow source segments
        # we're about to discard.
        if getattr(settings, "SUBTITLE_CPS_ENFORCEMENT", True) and transcript and not _will_translate:
            try:
                from backend.services.subtitle_formatter import (
                    enforce_readability, compute_readability_report,
                )
                from backend.models import TranscriptSegment
                _ts_models = [
                    t if isinstance(t, TranscriptSegment) else TranscriptSegment(**t)
                    for t in transcript
                ]
                # Build the readability kwargs from config so the source-language
                # (no-translate) path honors the same settings as the polish loop
                # and the translation path. Without this it fell through to the
                # function-signature defaults (notably max_duration_ms) and ignored
                # SUBTITLE_MAX_DURATION_MS / SUBTITLE_MAX_CPS / SUBTITLE_MAX_CHARS_PER_LINE
                # / SUBTITLE_MIN_DURATION_MS / SUBTITLE_SMART_LINE_BREAKS — a slow
                # English cue between 4.5s and 9s got split that the configured 9s
                # cap would have kept whole.
                _src_enforce_kwargs = dict(
                    max_cps=float(getattr(settings, "SUBTITLE_MAX_CPS", 20.0)),
                    max_chars_per_line=int(getattr(settings, "SUBTITLE_MAX_CHARS_PER_LINE", 42)),
                    min_duration_ms=int(getattr(settings, "SUBTITLE_MIN_DURATION_MS", 833)),
                    max_duration_ms=int(getattr(settings, "SUBTITLE_MAX_DURATION_MS", 9000)),
                    smart_line_breaks=bool(getattr(settings, "SUBTITLE_SMART_LINE_BREAKS", True)),
                )
                # Iterate the readability enforcer until the score plateaus.
                # Single-pass leaves cascade artifacts (Pass 2 extends a short
                # segment, Pass 4 caps it back below min_dur, score stays low).
                _readable = _ts_models
                _best_readable = list(_ts_models)
                _best_score = -1.0
                for _ in range(4):
                    _readable = enforce_readability(list(_readable), **_src_enforce_kwargs)
                    try:
                        _sc = float(compute_readability_report(list(_readable)).get("score", 0) or 0)
                    except Exception:
                        _sc = 0.0
                    if _sc > _best_score + 0.5:
                        _best_score = _sc
                        _best_readable = list(_readable)
                    else:
                        break
                _readable = _best_readable
                transcript = [
                    t.model_dump() if hasattr(t, "model_dump") else dict(t)
                    for t in _readable
                ]
                logger.info(
                    "[%s] Raw transcript reflowed for readability: %d → %d segments",
                    job_id, len(_ts_models), len(transcript),
                )
                # Once-per-job timing-provenance summary: how many cues are
                # word-timed vs. char-proportional. Makes timing-quality regressions
                # (e.g. polish wiping word timing) visible at a glance.
                try:
                    from backend.services.sentence_segmenter import timing_provenance_report
                    _tp = timing_provenance_report(transcript)
                    logger.info(
                        "[%s] Cue timing provenance: %d/%d word-timed (%.1f%%), "
                        "%d char-proportional",
                        job_id, _tp["word_timed"], _tp["total"],
                        _tp["pct_word_timed"], _tp["proportional"],
                    )
                except Exception:
                    pass
            except Exception as _re_err:
                logger.warning(
                    "[%s] Raw transcript readability pass failed (%s) — keeping Whisper output as-is",
                    job_id, _re_err,
                )

        # ── Music suppression + marking (Task 4) ──
        # In sustained music-only spans (OP/ED themes, insert songs), DROP Whisper's
        # hallucinated lyrics/vocalisations and positively label the span with a
        # "[♪ music ♪]" marker instead. Dialogue OVER music is classified `speech`
        # (not `music`) by the spectral classifier, so real dialogue is untouched.
        # Markers are language-neutral and pass through the translator verbatim.
        # One classify pass feeds both suppression and marking. No-ops gracefully
        # if audio/numpy is missing.
        if getattr(settings, "SUBTITLE_MARK_MUSIC", True) and transcript:
            try:
                _audio_wav = os.path.join(job_dir, "audio.wav")
                if os.path.isfile(_audio_wav):
                    from backend.services.audio_analyzer import mark_and_suppress_music
                    transcript, _n_suppressed, _n_markers = await mark_and_suppress_music(
                        _audio_wav, transcript,
                        min_seconds=float(getattr(settings, "SUBTITLE_MUSIC_MIN_SEC", 5.0)),
                        suppress=bool(getattr(settings, "SUBTITLE_SUPPRESS_SPEECH_IN_MUSIC", True)),
                        min_overlap_frac=float(getattr(settings, "SUBTITLE_MUSIC_SUPPRESS_OVERLAP", 0.6)),
                        vocalizations_only=bool(getattr(settings, "SUBTITLE_MUSIC_SUPPRESS_VOCALIZATIONS_ONLY", True)),
                    )
                    if _n_suppressed or _n_markers:
                        logger.info(
                            "[%s] Music suppression+marking: dropped %d hallucinated "
                            "speech cue(s) over music, inserted %d [♪ music ♪] cue(s)",
                            job_id, _n_suppressed, _n_markers,
                        )
            except Exception as _mm_err:
                logger.warning(
                    "[%s] Music suppression/marking skipped (%s)", job_id, _mm_err)

        # ── Final de-duplication pass ──
        # The per-segment hallucination filters run inside the Whisper stage, but
        # speaker fusion, sentence resegmentation and the readability reflow can
        # all re-introduce duplicates downstream: back-to-back identical cues
        # (observed as ``[11:25] …`` twice in a row) and scattered repetition-loop
        # hallucinations (the garbled ``ドーリアンリ`` name repeated 8× across the
        # episode). Run BOTH collapses one last time on the fully-assembled
        # transcript — this is the version that gets persisted, translated and
        # exported, so it's the one the user actually sees in the TXT/SRT/VTT.
        if transcript:
            try:
                from backend.services.transcript_dedup import (
                    collapse_adjacent_duplicates, drop_repetition_loops,
                    collapse_overlapping_duplicates,
                )
                _pre_dedup = len(transcript)
                transcript, _adj = collapse_adjacent_duplicates(transcript)
                # Overlap + similarity collapse catches near-duplicate
                # re-transcriptions that aren't strictly adjacent or identical
                # (the gap-fill pass landing the same line a few hundred ms off
                # the primary cue). TranscriptSegment dicts use start/end keys.
                transcript, _ovl = collapse_overlapping_duplicates(transcript)
                transcript, _loop = drop_repetition_loops(transcript)
                if _adj or _ovl or _loop:
                    logger.info(
                        "[%s] Final transcript dedup: %d → %d segments "
                        "(%d adjacent dup, %d overlapping near-dup, %d repetition-loop)",
                        job_id, _pre_dedup, len(transcript), _adj, _ovl, _loop,
                    )
            except Exception as _dd_err:
                logger.warning(
                    "[%s] Final transcript dedup skipped (%s)", job_id, _dd_err)

        # ── Transcript readability score ──
        # Returns a Netflix-style A-F grade + per-axis sub-scores (CPS,
        # line length, duration, gap). Persisted on the job so the Analysis
        # page can display a readability card next to the reframe report.
        transcript_readability = None
        if transcript:
            try:
                from backend.services.subtitle_formatter import compute_readability_report
                from backend.models import TranscriptSegment
                _r_models = [
                    t if isinstance(t, TranscriptSegment) else TranscriptSegment(**t)
                    for t in transcript
                ]
                transcript_readability = compute_readability_report(_r_models)
                logger.info(
                    "[%s] Transcript readability: grade %s (%.1f/100) — CPS %.1f compliance, "
                    "avg %.1f cps / peak %.1f cps over %d segments%s",
                    job_id,
                    transcript_readability.get("grade"),
                    transcript_readability.get("score", 0),
                    transcript_readability.get("cps_compliance_pct", 0),
                    transcript_readability.get("avg_cps", 0),
                    transcript_readability.get("max_cps_observed", 0),
                    transcript_readability.get("total_segments", 0),
                    " (CJK profile)" if transcript_readability.get("is_cjk") else "",
                )
            except Exception as _rd_err:
                logger.warning(
                    "[%s] Readability scoring failed: %s",
                    job_id, _rd_err,
                )


        return {
            "transcript": transcript,
            "detected_lang": _detected_lang,
            "bg_source": _bg_source,
            "bg_target": _bg_target,
            "will_translate": _will_translate,
            "polished_in_critical_path": _polished_in_critical_path,
            "readability": transcript_readability,
        }

    async def _early_chain_runner(_evt, _payload, _engine_fut):
        """Wait for the perceiver's early transcript gate; when it fires
        BEFORE the engine finishes, run the transcript chain quietly and
        start translation immediately. Returns None when the engine won (no
        early work), else {fingerprint, res, pp_task} for adoption."""
        _evt_wait = asyncio.create_task(_evt.wait())
        try:
            await asyncio.wait({_evt_wait, _engine_fut},
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not _evt_wait.done():
                _evt_wait.cancel()
        if not _evt.is_set():
            return None  # engine finished first — classic serial path
        # Face-loop priority: on a weak local GPU the concurrent translation
        # chain (CPU/GIL) starves the face loop ~2.3x for no net total-time gain
        # (measured: perceive 5.4→12.6 min on a GTX 1650, total unchanged). Defer
        # translation to the classic post-engine path so the face loop runs at
        # full speed — the fast-analysis behaviour of the early Jul-19 runs.
        # Polish-only jobs (source == target) skip the CPU-heavy translation
        # machinery — their chain is HTTP-await-bound on the remote Companion,
        # so the weak-GPU face-loop-priority deferral doesn't apply to them.
        # Mirrors the target/source resolution used by the chain itself.
        _lang0 = (_payload.get("language") or "").strip().lower()
        _src0 = (job.language or "").strip().lower() or _lang0
        _tgt0 = (job.subtitle_language or "").strip().lower()
        if not _tgt0 and _src0 and _src0 not in ("en", "english"):
            _tgt0 = "en"
        _polish_only0 = not (_tgt0 and _tgt0 != _src0)
        if not _early_translation_overlap_allowed(polish_only=_polish_only0):
            logger.info(
                "[%s] EARLY translation overlap deferred (face-loop priority on "
                "this GPU) — translation runs right after the face loop", job_id)
            return None
        _segs = _payload.get("segments") or []
        _tl = _payload.get("timeline")
        _lang = _payload.get("language") or ""
        _fp = _transcript_fingerprint(_segs, _tl, _lang)
        logger.info(
            "[%s] EARLY overlap: transcript + diarization landed mid-face-loop "
            "(%d segments) — starting transcript chain + translation now",
            job_id, len(_segs))
        # Free the Companion's whisper VRAM NOW: the transcription that
        # published this payload is complete (the bridge micro-decodes run
        # INSIDE transcribe(), before the gate fires) and the chain below is
        # about to load the 12B LLM onto the SAME GPU. Without this the
        # sidecar (~1.6-4 GB) stays resident for the rest of the face loop
        # and can push the LLM into partial offload. Best-effort and
        # idempotent: the post-join release still runs, an in-flight decode
        # wins server-side (409), and the tier-A timing pass cold-restarts
        # the sidecar when it needs it.
        try:
            from backend.services.reframer_audio import remote_whisper_release
            asyncio.create_task(asyncio.to_thread(remote_whisper_release))
        except Exception:
            pass
        _res = await _transcript_chain(_segs, _tl, _lang, quiet=True)
        _pp_task = None
        try:
            if _res and _res.get("transcript"):
                _pp_job_e = await database.load_job(job_id) or job
                _pp_task = asyncio.create_task(_background_post_processing(
                    job_id, list(_res["transcript"]), orchestrator, _pp_job_e,
                    polished_already=_res["polished_in_critical_path"]))
                logger.info(
                    "[%s] EARLY translation started (%s) — overlapped with the "
                    "face loop", job_id,
                    "translate+polish" if _res.get("will_translate")
                    else "source polish only")
        except Exception as _ep_err:
            logger.warning("[%s] early translation start failed (%s) — the "
                           "classic path will translate", job_id, _ep_err)
            _pp_task = None
        return {"fingerprint": _fp, "res": _res, "pp_task": _pp_task}

    # Early-overlap gate: enabled on Companion rigs only (translation must
    # not fight the face loop for the LOCAL card's VRAM), never on resumed
    # runs (their transcript is checkpoint-restored, not gate-published).
    _early_chain_task = None
    _early_hook = None
    if (not _resumed_from_checkpoint
            and bool(getattr(settings, "PIPELINE_EARLY_TRANSLATION", True))):
        try:
            from backend.services import ollama_registry as _oreg_e
            _early_ok = await _oreg_e.remote_primary_vram_gb_resolved() >= 7.0
        except Exception:
            _early_ok = False
        if _early_ok:
            _early_evt = asyncio.Event()
            _early_payload: dict = {}
            _early_loop = asyncio.get_running_loop()

            def _early_hook(segments, timeline, language):  # perceiver thread
                _early_payload["segments"] = segments
                _early_payload["timeline"] = timeline
                _early_payload["language"] = language
                _early_loop.call_soon_threadsafe(_early_evt.set)

    if not _resumed_from_checkpoint:
        engine = ReframeEngine(video_path, sample_fps=_sample_fps,
                               aspect_ratio="9:16", trace_path=_trace_path,
                               source_language=_engine_source_lang,
                               transcribe_audio_path=_engine_stem,
                               early_transcript_hook=_early_hook)
        async with _stage_timer(job_id, "reframer_analysis"):
            _engine_fut = asyncio.create_task(
                asyncio.to_thread(engine.analyze, _engine_progress))
            if _early_hook is not None:
                _early_chain_task = asyncio.create_task(
                    _early_chain_runner(_early_evt, _early_payload, _engine_fut))
            try:
                reframer_plan = await _engine_fut
            except BaseException:
                if _early_chain_task is not None:
                    _early_chain_task.cancel()
                raise
        perception = engine.perception
        _log_gpu_memory(job_id, "post-reframer")
        # Optimization #4: join the frame+audio extraction that ran concurrently
        # with the perceive stage above, before clip detection consumes the
        # frames. Any extraction error surfaces here exactly as it would have
        # synchronously (the RuntimeError propagates and fails the job).
        if _extract_task is not None:
            frames, scene_cut_timestamps = await _extract_task
            total_frames = len(frames)
            _extract_task = None
            logger.info("[%s] Extraction joined after perceive — %d frames ready",
                        job_id, total_frames)
        # Tag the transcription stage with WHERE it ran (remote server /
        # local GPU / CPU) for the job's stage-timing display.
        try:
            from backend.services.pipeline_helpers import _record_stage_location
            _wdev = str(getattr(engine, "_perceiver_audio_device", "") or "")
            if _wdev:
                _loc = ("remote" if _wdev == "remote"
                        else "local_gpu" if _wdev.startswith("cuda")
                        else "cpu")
                _record_stage_location(job_id, "transcription", _loc)
                # Transcription is DONE on the Companion — release its whisper
                # sidecar so the GPU's VRAM is fully available to Ollama for
                # the LLM-heavy phases that start right now (translation,
                # polish, summary, SEO). On an 8 GB shared card a resident
                # whisper server forces the LLM to spill layers to CPU —
                # several-times-slower generation for the entire phase. Any
                # later whisper call (native-translate timing pass) simply
                # cold-restarts the sidecar. Fire-and-forget, best-effort.
                if (_loc == "remote"
                        and getattr(settings, "WHISPER_REMOTE_RELEASE_AFTER_TRANSCRIBE", True)):
                    from backend.services.reframer_audio import remote_whisper_release
                    _rel_task = asyncio.create_task(
                        asyncio.to_thread(remote_whisper_release))
                    _BACKGROUND_TASKS.add(_rel_task)
                    _rel_task.add_done_callback(_BACKGROUND_TASKS.discard)
                    # Chain a translation-model warm-up behind the release:
                    # the freed VRAM loads qwen while the pipeline is still
                    # in the repair/bridge/fusion stages, so the first
                    # polish batch runs on a hot model.
                    _warm_translation_model(job_id, after=_rel_task)
        except Exception:
            pass
        # Tag AI inference (vision + text) with the GPU/host that serves it, so
        # the Compute card shows the LLM/vision device too — the Companion when
        # it's the primary Ollama host, else the local card. Cloud providers have
        # no GPU to name here.
        try:
            from backend.services.pipeline_helpers import _record_stage_location
            from backend.services import ollama_registry as _oreg
            _chain = [p.strip() for p in (getattr(settings, "AI_FALLBACK_CHAIN", "") or "").split(",") if p.strip()]
            if _chain and _chain[0] == "ollama":
                _h = _oreg.primary_host()
                if _h is not None:
                    _record_stage_location(
                        job_id, "ai_inference",
                        "local_gpu" if _oreg.is_local_gpu_host(_h.url)
                        else (_h.gpu_name or _h.name or "remote"))
        except Exception:
            pass
        if _vs_executor is not None:
            _vs_executor.shutdown(wait=False)

        # Checkpoint the (expensive) engine output so a failed/interrupted run
        # can RESUME here next time — skipping detection + transcription —
        # instead of re-running the whole engine. Best-effort: never break the
        # run over a serialization hiccup.
        _ckpt_saved = await pipeline_checkpoint.save_engine_checkpoint(
            job_id, perception, reframer_plan,
            signature=_engine_ckpt_signature,
            audio_meta={
                "device": getattr(engine, "_perceiver_audio_device", None),
                "model": getattr(engine, "_perceiver_audio_model", None),
                "requested": getattr(engine, "_perceiver_audio_model_requested", None),
            },
        )
        # Surface a CHECKPOINT marker in the processing log so the user can see
        # exactly where a restart will pick up — detection + transcription are
        # now saved; a crash after this point resumes here instead of re-running
        # the most expensive ~25 min stage.
        if _ckpt_saved:
            try:
                await broadcast_ws(job_id, {
                    "type": "checkpoint",
                    "message": (
                        "Checkpoint reached — detection + transcription saved. "
                        "If the job restarts, it resumes from here."),
                })
            except Exception:
                pass

    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 57,
        "Finalizing speaker analysis + freeing GPU memory...",
        heartbeat_label="speaker analysis wrap-up",
    )
    # Whisper ran inside the Perceiver. Normally free its VRAM now (before the
    # VLM/summary stage). EXCEPTION: when this job will do a Whisper-native
    # audio→English translate, KEEP the engine loaded so that pass REUSES it
    # (no second load) — the translate step frees the VRAM afterwards, and a
    # defensive release runs right before the summary regardless of path.
    # On a RESUMED run no Whisper was loaded (the transcript came from the
    # checkpoint), so this release/keep dance is a no-op and is skipped.
    if not _resumed_from_checkpoint:
        from backend.services.language_codes import normalize_lang_code as _nlc
        _det_lang_pp = _nlc(getattr(perception, "detected_language", "") or "")
        _pp_tgt = _nlc(job.subtitle_language or "")
        _pp_src = _nlc(job.language or "") or _det_lang_pp
        if not _pp_tgt and _pp_src and _pp_src not in ("en", "english"):
            _pp_tgt = "en"  # auto-translate non-English → English
        _keep_whisper_for_translate = (
            bool(getattr(settings, "WHISPER_TRANSLATE_TO_EN", True))
            and _pp_tgt == "en"
            and _pp_src not in ("en", "english", "")
            and bool(getattr(perception, "transcript_segments", None))
        )
        if _keep_whisper_for_translate:
            logger.info(
                "[%s] Keeping Whisper engine loaded for native audio→English translate "
                "(reuse — no second load on small GPUs)", job_id)
        else:
            await _release_whisper_vram(job_id)
            _log_gpu_memory(job_id, "post-whisper-release")
            _vram_snapshot("post_whisper_release", job_id)

    # Safety join for optimization #4: on a checkpoint-resumed run the engine
    # block (which joins the overlapped extraction) is skipped, so join here —
    # a convergence point both paths reach before clip detection. Idempotent:
    # a no-op when the engine block already joined it.
    if _extract_task is not None:
        frames, scene_cut_timestamps = await _extract_task
        total_frames = len(frames)
        _extract_task = None

    _n_face_samples = sum(1 for v in (perception.face_timeline or {}).values() if v)
    logger.info(
        "[%s] Reframer analysis complete: %d face samples, %d scene cuts, "
        "%d transcript segments, %d keyframes, %d strategies",
        job_id, _n_face_samples, len(perception.scene_cuts or []),
        len(perception.transcript_segments or []),
        len(reframer_plan.keyframes or []),
        len(reframer_plan.strategy_log or []),
    )
    # ── Cross-video contamination trace ───────────────────────────────────────
    # Prove the analyzed audio/video belong to THIS job and show the RAW Whisper
    # source: if a later "transcript belongs to a different video" report comes
    # in, this pins whether the source transcript was already wrong at perception
    # time (wrong/stale audio → upstream) or only became wrong downstream.
    try:
        import os as _os
        _vid = f"/data/uploads/{job_id}/video.mp4"
        _aud = f"/data/uploads/{job_id}/audio.wav"
        _vsz = _os.path.getsize(_vid) if _os.path.exists(_vid) else -1
        _asz = _os.path.getsize(_aud) if _os.path.exists(_aud) else -1
        _segs0 = (getattr(perception, "transcript_segments", None) or [])[:4]
        _raw = " | ".join((getattr(s, "text", "") or "")[:50] for s in _segs0)
        logger.info(
            "[%s] PERCEIVE-TRACE video=%.1fMB audio=%.1fMB lang=%s raw_source[0:4]: %s",
            job_id, _vsz / 1e6, _asz / 1e6,
            getattr(perception, "detected_language", "?"), _raw)
    except Exception:
        pass

    # ── Problem-driven repair (evaluate → re-detect → correct) ──
    # The evaluator localizes every HIGH face_missing second; re-detect
    # densely inside just those windows (YuNet on downscaled frames, no
    # VRAM) and insert corrective keyframes. Runs BEFORE the bridge so the
    # corrected plan is what exports, overlays and per-clip grades see; the
    # post-run ReframeReport then shows the post-repair numbers.
    cancel_check()
    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 59,
        "Repairing reframe windows + preparing render plan...",
        heartbeat_label="reframe repair",
    )

    # ── Repair + bridge as ONE background task, overlapped with the
    # transcript chain (speaker fusion → voiceprint → source polish) below.
    # Both sides are independent: repair mutates the PLAN + face timeline
    # (read again only after the join), the transcript chain reads only
    # ``perception.transcript_segments`` / speaker_timeline. Joined before
    # anything touches render_plan/scenes/subject_track. On the observed run
    # this hides the ~3 min repair+bridge inside the multi-minute polish.
    async def _repair_and_bridge():
        try:
            if bool(getattr(settings, "REFRAMER_PROBLEM_REPAIR", True)):
                from backend.services.reframer_repair import repair_high_problem_windows
                _repair_stats = await asyncio.to_thread(
                    repair_high_problem_windows, video_path, reframer_plan, perception)
                if _repair_stats.get("keyframes_inserted"):
                    logger.info(
                        "[%s] Reframe repair: %d corrective keyframe(s) across %d "
                        "window(s), %d dense detection sample(s) added",
                        job_id, _repair_stats["keyframes_inserted"],
                        _repair_stats["windows"], _repair_stats["samples_added"])
        except Exception as _rr_err:
            logger.warning("[%s] Reframe repair skipped: %s", job_id, _rr_err)

        # Bridge — convert reframer output into Fez data contracts. Runs OFF
        # the event loop: to_fez_scenes decodes scene thumbnails with ffmpeg
        # (minutes on a 2-hour source when the batch pass degrades to
        # per-scene seeks); inline it froze heartbeats (2026-07-03 21:32 run).
        # Must run AFTER repair — it reads the corrected plan.
        async with _stage_timer(job_id, "bridge_conversion"):
            def _run_bridge():
                rp = to_fez_render_plan(
                    reframer_plan, perception,
                    src_w=source_width, src_h=source_height,
                    target_w=1080, target_h=1920,
                    fps=video_fps, total_duration=video_duration,
                )
                sc = to_fez_scenes(
                    perception, reframer_plan,
                    video_path=video_path, frames_dir=frames_dir,
                )
                st = to_fez_subject_track(perception, reframer_plan)
                return rp, sc, st

            return await asyncio.to_thread(_run_bridge)

    _plan_prep_task = asyncio.create_task(_repair_and_bridge())

    # ── Transcript chain: adopt the early-overlap result or run inline ──
    _pp_early_task = None
    _chain_early = None
    if _early_chain_task is not None:
        if not _early_chain_task.done():
            # The overlapped chain outlived the face loop (it can only START
            # once Whisper delivers, and a max-quality decode lands late) —
            # without this the heartbeat keeps narrating the PREVIOUS stage
            # ("reframe repair", which actually took ~1 min) for however many
            # minutes the polish still needs. Say what is really running.
            await _update_progress(
                job_id, JobStatus.ANALYZING_SCENES, 60,
                "Finishing the overlapped transcript work (polish/translation)...",
                heartbeat_label="transcript polish",
            )
        try:
            _chain_early = await _early_chain_task
        except Exception as _ec_err:
            logger.warning(
                "[%s] Early transcript chain failed (%s) — running inline",
                job_id, _ec_err)
            _chain_early = None
    from backend.services.language_codes import normalize_lang_code as _fp_norm
    _fp_now = _transcript_fingerprint(
        getattr(perception, "transcript_segments", None) or [],
        getattr(perception, "speaker_timeline", None),
        _fp_norm(getattr(perception, "detected_language", "") or ""))
    if (_chain_early and _chain_early.get("res")
            and _chain_early.get("fingerprint") == _fp_now):
        _cr = _chain_early["res"]
        _pp_early_task = _chain_early.get("pp_task")
        logger.info(
            "[%s] EARLY transcript chain ADOPTED (fingerprint match) — "
            "translation has been running since mid-face-loop", job_id)
    else:
        if _chain_early:
            logger.warning(
                "[%s] EARLY transcript chain DISCARDED (fingerprint mismatch — "
                "sequential Whisper fallback or post-join edits changed the "
                "transcript); re-running the chain inline", job_id)
            _pt = _chain_early.get("pp_task")
            if _pt is not None and not _pt.done():
                _pt.cancel()
        _cr = await _transcript_chain(
            getattr(perception, "transcript_segments", None) or [],
            getattr(perception, "speaker_timeline", None),
            getattr(perception, "detected_language", "") or "",
            quiet=False)
    transcript = _cr["transcript"]
    _detected_lang = _cr["detected_lang"]
    _bg_source = _cr["bg_source"]
    _bg_target = _cr["bg_target"]
    _will_translate = _cr["will_translate"]
    _polished_in_critical_path = _cr["polished_in_critical_path"]
    transcript_readability = _cr["readability"]

    # The bridge is done — say so. Without this the keepalive kept reading
    # "render plan conversion" (with an ever-growing clock) through speaker
    # fusion + the multi-minute source polish that follow.
    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 61,
        "Fusing speakers + polishing the source transcript...",
        heartbeat_label="source transcript polish",
    )

    # ── Join the overlapped repair + bridge task ──
    # Everything from here on reads render_plan / scenes / subject_track (and
    # the repair-corrected reframer_plan), so this is the convergence point.
    # The task normally finished long ago — the transcript chain above runs
    # for minutes; a crash inside it surfaces here exactly as it would have
    # inline.
    cancel_check()
    render_plan, scenes, subject_track = await _plan_prep_task

    # JobResult has no render_plan field, so persist the plan as a sidecar
    # JSON the /api/jobs/{id}/render_plan endpoint can serve to the NLE editor.
    # Built + serialized in a worker thread: these sidecars reach tens of MB on
    # long sources, and a synchronous json.dump froze heartbeats and WebSocket
    # broadcasts for seconds.
    try:
        def _write_render_plan_sidecar():
            _payload = fastjson.dumps_bytes(
                render_plan.to_dict(), default=database._numpy_safe_default)
            with open(os.path.join(job_dir, "render_plan.json"), "wb") as _rpf:
                _rpf.write(_payload)
        await asyncio.to_thread(_write_render_plan_sidecar)
        logger.info("[%s] render_plan.json written (%d ops)", job_id, len(render_plan.ops))
    except Exception as _rpe:
        logger.warning("[%s] render_plan.json write failed: %s", job_id, _rpe)

    # Confirm the reframer-internal RenderPlan (with per-scene signals)
    # also persisted, plus the per-decision JSONL trace. Surfaces in
    # /api/logs/export so the Claude reviewer has the full picture
    # without needing shell access to the job directory.
    try:
        _scene_signals_count = sum(
            1 for sc in (reframer_plan.scenes or []) if sc.get("signals"))
        _trace_size = (os.path.getsize(_trace_path)
                       if os.path.exists(_trace_path) else 0)
        logger.info(
            "[%s] reframer artifacts: scenes_with_signals=%d "
            "reframe_trace.jsonl=%d bytes",
            job_id, _scene_signals_count, _trace_size)
    except Exception:
        pass

    # ── Detection overlay sidecar for the reframer preview ──
    # Captures the face / subject / motion / speech timelines so the
    # VideoEditor canvas overlay can draw spatial boxes that match the
    # render plan. Served by /api/jobs/{id}/detection_overlay.
    try:
        def _write_overlay_sidecar():
            # Build AND serialize in the thread — the overlay carries full
            # face/person timelines (tens of MB on a 2-hour source).
            _overlay = serialize_detection_overlay(perception, reframer_plan)
            _payload = fastjson.dumps_bytes(
                _overlay, default=database._numpy_safe_default)
            with open(os.path.join(job_dir, "detection_overlay.json"), "wb") as _odf:
                _odf.write(_payload)
            return (len(_overlay.get("face_timeline", {})),
                    len(_overlay.get("person_timeline", {})))
        _face_n, _person_n = await asyncio.to_thread(_write_overlay_sidecar)
        logger.info(
            "[%s] detection_overlay.json written (%d face samples, %d person samples)",
            job_id, _face_n, _person_n,
        )
    except Exception as _ovre:
        logger.warning("[%s] detection_overlay.json write failed: %s", job_id, _ovre)

    # ── Reframe quality grade (A-F, 0-100 score, per-axis sub-scores) ──
    reframe_report = None
    try:
        from backend.services.reframe_evaluator import ReframeEvaluator
        _grade = await asyncio.to_thread(
            ReframeEvaluator(reframer_plan, perception).run
        )
        reframe_report = _grade.to_dict()
        reframe_report.pop("second_scores", None)
        logger.info(
            "[%s] reframe grade: %s (%.0f/100)", job_id,
            reframe_report.get("grade"), reframe_report.get("overall_score", 0),
        )
        if reframe_report:
            from backend.services.reframe_evaluator import ReframeEvaluator
            _summary = ReframeEvaluator.summarise_problems(_grade)
            logger.info(
                "[%s] reframe problems: %s",
                job_id, _summary,
            )
            _high = [p for p in (_grade.problems or []) if p.get('severity') == 'HIGH']
            for _p in _high[:5]:
                logger.warning(
                    "[%s] HIGH %s @ t=%ds: crop_x=%s face_cx=%s "
                    "(kf_bracket: %s→%s)",
                    job_id, _p.get('type'), _p.get('time_sec', 0),
                    _p.get('crop_x', '?'), _p.get('best_face_cx', '?'),
                    _p.get('keyframe_t_ms_before', '?'),
                    _p.get('keyframe_t_ms_after', '?'),
                )
    except Exception as _ge:
        logger.warning("[%s] reframe grade failed: %s", job_id, _ge)

    # Seed the speaker-name map so the transcript UI has stable colour keys.
    _speakers = sorted({t.get("speaker", "Speaker 1") for t in transcript})
    speaker_names = {s: s for s in _speakers}

    # ── Compute summary: what ran on GPU vs CPU ──────────────────
    # Three-stage snapshot so the Analysis page can show "did the GPU
    # actually get used?" without making the user export and grep
    # logs. Each stage decides independently and can silently fall to
    # CPU (different code paths, different reasons), so each gets
    # its own row in the Compute card.
    compute_summary = _build_compute_summary(engine, perception)
    if _resumed_from_checkpoint:
        # On a resumed run the live ``engine`` is a stub and frame extraction
        # was served from cache (no fresh LAST_EXTRACTION_LABEL), so some rows
        # can't be rebuilt this run. Keep the prior run's rows underneath so the
        # Compute card stays complete; anything we did rebuild wins on top.
        compute_summary = {**_prior_compute_summary, **compute_summary}
    logger.info(
        "[%s] compute summary: %s",
        job_id,
        ", ".join(f"{k}={v.get('device')}" for k, v in compute_summary.items()),
    )

    # Positive confirmation of GPU usage in the live log (the cpu_fallback
    # warning below only fires on a FALLBACK, so a healthy GPU run was silent).
    try:
        _gpu_stages = [k for k, v in compute_summary.items()
                       if str(v.get("device", "")).startswith("cuda")]
        if _gpu_stages:
            await broadcast_ws(job_id, {
                "type": "compute_info",
                "message": f"Ran on GPU (cuda): {', '.join(_gpu_stages)}.",
            })
    except Exception:
        pass

    # ── CPU-fallback warning ──
    # When GPU acceleration is enabled the user EXPECTS the GPU. If any heavy
    # stage actually ran on CPU (CUDA-only torch missing, CTranslate2 "CUDA
    # failed", GPU not passed through, etc.) the run is ~10-30x slower and used
    # to look "stuck". Surface it as a visible job warning + WS notice so the
    # UI can tell the user instead of silently crawling.
    try:
        from backend.services.pipeline_helpers import cpu_fallback_stages
        _cpu_stages = cpu_fallback_stages(compute_summary)
        if _cpu_stages and bool(getattr(settings, "GPU_ACCELERATION_ENABLED", False)):
            _names = ", ".join(_cpu_stages)
            _warn = (
                f"Running on CPU: {_names}. The GPU was enabled but couldn't be "
                "used — analysis is much slower (~10–30×). Check that the "
                "container sees the GPU (nvidia-container-toolkit, host driver "
                "≥ R525, and the CUDA torch build)."
            )
            _record_pipeline_warning(job_id, _warn)
            logger.warning("[%s] %s", job_id, _warn)
            try:
                await broadcast_ws(job_id, {
                    "type": "compute_warning",
                    "level": "warning",
                    "message": _warn,
                    "cpu_stages": _cpu_stages,
                })
            except Exception:
                pass
    except Exception as _cpu_warn_err:
        logger.debug("[%s] CPU-fallback warning skipped: %s", job_id, _cpu_warn_err)

    await database.update_job_status(
        job_id,
        scenes=scenes,
        transcript=transcript,
        subject_track=subject_track,
        reframe_report=reframe_report,
        compute_summary=compute_summary,
        transcript_readability=transcript_readability,
        speaker_names=speaker_names,
        language=getattr(perception, "detected_language", "") or "",
        default_layout_mode="single",
        scene_cut_timestamps=[round(c / 1000.0, 3) for c in (perception.scene_cuts or [])],
    )
    _n_segs = len(transcript)
    _n_scenes_val = len(scenes)
    # _detected_lang was hoisted above (right after the bridge conversion).
    _lang_note = f" [{_detected_lang}]" if _detected_lang else ""
    # Keep the in-memory compat_stubs dict in sync so the background
    # post-processing task can use it as a reliable fallback even when
    # job.language is empty (e.g. reprocessed or test jobs).
    if _detected_lang:
        from backend.services.compat_stubs import _last_detected_language
        _last_detected_language["lang"] = _detected_lang
    # "Scene analysis complete", not "Analysis complete" — the job is barely
    # halfway (translation, summary, clips all follow) and the old wording made
    # the UI announce completion twice.
    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 62,
        f"Scene analysis complete — {_n_scenes_val} scenes, {_n_segs} transcript segments{_lang_note}",
    )

    # ── Subtitle translation + target-language polish (right after transcription
    # + speaker assignment; BEFORE summary + clips) ──
    # Translation runs as early as possible — on the freshly transcribed,
    # speaker-labelled, deduped, music-marked transcript — so the translated
    # subtitles are produced immediately after transcription/diarization and are
    # never blocked or delayed by the summary or clip stages. Offline NMT does
    # the translation; the OpenRouter editorial model only polishes the result
    # for readability (meaning + timing preserved). The clip-dependent finishers
    # (caption refresh + Auto-SEO) still run AFTER clips in
    # ``_run_post_clip_followups``.
    cancel_check()
    if _will_translate:
        await _update_progress(
            job_id, JobStatus.TRANSLATING, 63, "Translating + polishing subtitles...",
        )
    logger.info(
        "[%s] invoking translate+polish (target=%s, source=%s, will_translate=%s)",
        job_id, _bg_target or "(none)", _bg_source or "auto", _will_translate,
    )
    _pp_result = None
    summary = None
    # Refined by _translation_stage once translation lands: the TRANSLATED
    # (target-language) transcript when one was produced, so the summary comes
    # out in the output language even on a weak local model. Initialized to the
    # source track so the post-clip fallback path always has something real.
    _summary_transcript = transcript

    async def _translation_stage():
        """Translate + polish, then adopt the finalized source track and pick
        the summary input. Extracted verbatim from the old inline block so it
        can run either serially (small shared local GPU — today's proven
        order) or as a task overlapped with clip detection (Companion rigs,
        where the clip stage reads only the RAW perception transcript and the
        two stages share no local VRAM)."""
        nonlocal _pp_result, transcript, _summary_transcript
        try:
            if _pp_early_task is not None:
                # Translation was pre-started by the early-overlap runner
                # (mid-face-loop, on the fingerprint-verified chain output) —
                # just collect it. Same call, same inputs, started earlier.
                _pp_result = await _pp_early_task
            else:
                _pp_job = await database.load_job(job_id) or job
                _pp_result = await _background_post_processing(
                    job_id, list(transcript), orchestrator, _pp_job,
                    polished_already=_polished_in_critical_path,
                )
        except Exception as _pp_err:
            logger.error(
                "[%s] translate+polish step raised (non-fatal — continuing): %s",
                job_id, _pp_err, exc_info=True,
            )
        # Adopt the SOURCE transcript exactly as post-processing finalized it —
        # polished on the no-translation / translation-failed paths — so the COMPLETE
        # save persists a clean transcript, never raw (Task 2). The translated track
        # is persisted separately as translated_transcript by post-processing.
        if _pp_result and _pp_result.get("source_transcript") is not None:
            transcript = _pp_result["source_transcript"]
        # Fail loud when a PLANNED translation did not produce target output (Task 3).
        if _will_translate:
            if _pp_result is None:
                # Crashed before it could translate OR run its source-language
                # fallback — last-resort polish so we never ship raw, plus a status.
                logger.error(
                    "[%s] translate+polish crashed before completing — polishing "
                    "source transcript as a last resort", job_id)
                try:
                    _src_models, _ = await _polish_transcript_loop(
                        job_id, list(transcript), orchestrator, _bg_source,
                        model_override=_resolve_polish_model_override(orchestrator))
                    if _src_models:
                        transcript = [
                            m.model_dump() if hasattr(m, "model_dump") else dict(m)
                            for m in _src_models
                        ]
                except Exception as _lp_err:
                    logger.warning("[%s] last-resort source polish failed: %s", job_id, _lp_err)
                await _set_translation_status(
                    job_id, "translation_failed",
                    "translate+polish step crashed; kept source-language transcript")
            elif not _pp_result.get("translated") and not _pp_result.get("failed_reason"):
                await _set_translation_status(
                    job_id, "translation_failed",
                    "planned translation produced no target-language output")
        _summary_transcript = transcript
        if _pp_result and _pp_result.get("translated") and _pp_result.get("target_transcript"):
            _summary_transcript = _pp_result["target_transcript"]
        # Free the Whisper engine in case transcription deferred its release so
        # a Whisper-native translate could reuse it. No-ops when already freed.
        await _release_whisper_vram(job_id)

    async def _generate_summary_stage():
        _s = None
        async with _stage_timer(job_id, "summary"):
            try:
                _sr = await orchestrator.generate_summary(
                    _summary_transcript, scenes, job_id, tier=tier,
                    output_language=(_pp_result or {}).get("output_lang", ""))
                _s = _sr[0] if isinstance(_sr, tuple) else _sr
            except Exception as _se:
                logger.warning(
                    "[%s] VLM summary failed (%s) — falling back to transcript summary",
                    job_id, _se,
                )
        _s_dict = _s.model_dump() if hasattr(_s, "model_dump") else _s
        if _s is None or not has_real_summary_content(_s_dict):
            try:
                _s = VideoSummary(**build_summary_from_transcript(
                    _summary_transcript, scenes))
            except Exception:
                _s = VideoSummary(
                    overview="Summary unavailable for this video.",
                    key_topics=[], tone="neutral",
                    estimated_audience="general", content_category="generic",
                )
        # Persist so the post-clip Auto-SEO (which reads job.summary for
        # prompt context) sees it.
        try:
            await database.update_job_status(job_id, summary=_s)
        except Exception as _sum_err:
            logger.debug("[%s] summary persist skipped: %s", job_id, _sum_err)
        return _s

    # ── Scheduling: how much of the LLM chain overlaps clip detection ──
    # Clip detection reads only the RAW perception transcript
    # (transcript_segments=perception.transcript_segments below) — it has NO
    # dependency on translation, polish, or the summary. Those outputs are
    # first consumed by _run_post_clip_followups, which already joins
    # _summary_task first. Three modes:
    #
    #  A. Companion rig (remote Ollama host ≥7 GB): run the WHOLE chain —
    #     translate+polish → summary — as one task overlapped with clip
    #     detection. The Companion holds the editorial/translation model and
    #     the clip vision model side by side; nothing shares the local card.
    #  B. Cloud editorial: translation stays serial (it may use the LOCAL
    #     Whisper-native/NMT path and the local card), but the summary —
    #     cloud text — overlaps clip detection as before.
    #  C. Shared small local GPU: today's fully serial order — the summary
    #     VLM and the clip judge must hand the one card to each other, and
    #     overlapping them just makes Ollama thrash model loads.
    _summary_task = None
    _summary_remote_vram = 0.0
    try:
        from backend.services import ollama_registry as _oreg
        _summary_remote_vram = await _oreg.remote_primary_vram_gb_resolved()
    except Exception:
        _summary_remote_vram = 0.0
    _overlap_llm_chain = (
        _summary_remote_vram >= 7.0
        and bool(getattr(settings, "PIPELINE_OVERLAP_TRANSLATION_CLIPS", True)))
    if _overlap_llm_chain:
        async def _llm_chain():
            await _translation_stage()
            cancel_check()
            return await _generate_summary_stage()
        _summary_task = asyncio.create_task(_llm_chain())
        logger.info(
            "[%s] Translate+polish → summary chain started CONCURRENT with "
            "clip detection (remote Ollama host with %.0f GB holds all "
            "models; clips read the raw perception transcript)",
            job_id, _summary_remote_vram)
    else:
        await _translation_stage()
        cancel_check()
        await _update_progress(
            job_id, JobStatus.GENERATING_SUMMARY, 70, "Generating video summary...",
        )
        if not _editorial_is_local:
            _summary_task = asyncio.create_task(_generate_summary_stage())
            logger.info(
                "[%s] Summary started concurrently with clip detection "
                "(cloud editorial — no local-GPU handoff needed)", job_id)
        else:
            summary = await _generate_summary_stage()


    # ── Clip detection (reframer clipper) ──
    cancel_check()
    # Offline Mode: hand the GPU from the editorial Ollama LLM (just used for
    # polish/translate/summary) to the local clip-detection vision model. No-op
    # in the cloud. Keeps the 4 GB GTX 1650 from trying to hold both at once.
    await _free_editorial_vram_before_local_clips(job_id, orchestrator)
    await _update_progress(
        job_id, JobStatus.DETECTING_CLIPS, 80, "Detecting viral clip candidates...",
    )
    clips = []
    clip_discovery_mode = None  # "vlm" | "signal_only" | None (set after run)
    async with _stage_timer(job_id, "clip_extraction"):
        try:
            from backend.services.reframer_clipper import ClipExtractor, ClipperConfig
            clipper_config = ClipperConfig.load(clipper_config_path())
            # Replicate cloud GPU is configured via app settings, not the
            # clipper_config.json file — overlay it so the clipper sees it.
            clipper_config.replicate_api_key = settings.REPLICATE_API_KEY
            clipper_config.replicate_model = settings.REPLICATE_MODEL
            clipper_config.replicate_enabled = (
                settings.REPLICATE_ENABLED
                and settings.resolve_ai_source("clip") == "cloud")
            # Clip-scoring editorial judge → local model.
            #  • Offline Mode: local best as primary, second-best as fallback —
            #    instead of the configured judge specs, whose fallback is a cloud
            #    model (a cloud call that would break "no cloud calls").
            #  • Cloud + EDITORIAL_LOCAL_FALLBACK: keep the cloud judge primary but
            #    set the FALLBACK to the local model, so when the cloud key is
            #    exhausted the judge still scores clips locally (otherwise scoring
            #    silently degrades to signal-only and ranks clips 1–100 by audio
            #    /visual heuristics, the symptom on the key-limited run).
            if _local_editorial_models:
                _judge_models = list(_local_editorial_models)
                # Companion-aware judge upgrade: hook/flow judging is an
                # editorial-quality task, and this ladder was sized for the
                # 4 GB LOCAL card (3B-class first so it stays resident). With
                # a big-VRAM Companion serving Ollama, the strongest model on
                # the rig — the same 12B that translates/polishes — judges
                # far better, especially on the non-English SOURCE transcript
                # the clip stage sees (translation still runs concurrently).
                # The small model stays as the fallback.
                if bool(getattr(settings, "CLIP_JUDGE_PREFER_LARGE", True)):
                    try:
                        from backend.services import ollama_registry as _oreg_j
                        _judge_vram = await _oreg_j.remote_primary_vram_gb_resolved()
                        if _judge_vram >= 7.0:
                            # The polish resolver returns None when the
                            # translation override EQUALS the editorial model
                            # (the run-42 trap) — fall back to sizing the
                            # active editorial model, then to the configured
                            # translation model, so an auto-selected 12B is
                            # still found.
                            _big_judge = _resolve_polish_model_override(orchestrator)
                            if not _big_judge:
                                try:
                                    _ji = orchestrator.get_editorial_model_info() if orchestrator else {}
                                    if (_ji.get("provider") or "").lower() == "ollama":
                                        _big_judge = (_ji.get("model") or "").strip()
                                except Exception:
                                    _big_judge = None
                            if not _big_judge:
                                _big_judge = (getattr(
                                    settings, "OLLAMA_TRANSLATION_MODEL", "") or "").strip() or None
                            if _big_judge:
                                from backend.services.local_models import _parse_params_b
                                _jp = _parse_params_b(_big_judge)
                                if _jp is None or _jp < float(getattr(
                                        settings, "TRANSLATION_LARGE_MODEL_MIN_PARAMS_B", 10.0)):
                                    logger.info(
                                        "[%s] Clip judge upgrade skipped: candidate "
                                        "'%s' is not a large model", job_id, _big_judge)
                                    _big_judge = None
                            if _big_judge and _big_judge not in _judge_models:
                                _judge_models = [_big_judge] + _judge_models
                                logger.info(
                                    "[%s] Clip judge upgraded to the rig's large "
                                    "model %s (Companion %.1f GB)",
                                    job_id, _big_judge, _judge_vram)
                            elif not _big_judge:
                                logger.info(
                                    "[%s] Clip judge upgrade skipped: no large "
                                    "model resolved (Companion %.1f GB)",
                                    job_id, _judge_vram)
                    except Exception as _jg_err:
                        logger.info("[%s] Clip judge upgrade skipped (%s)",
                                    job_id, _jg_err)
                if _editorial_is_local:
                    clipper_config.judge_primary = f"ollama:{_judge_models[0]}"
                    clipper_config.judge_fallback = (
                        f"ollama:{_judge_models[1]}"
                        if len(_judge_models) > 1 else "")
                elif not (clipper_config.judge_fallback or "").startswith("ollama:"):
                    clipper_config.judge_fallback = f"ollama:{_judge_models[0]}"
                logger.info(
                    "[%s] Clip judge → %s%s", job_id,
                    clipper_config.judge_primary or "(configured)",
                    f" → {clipper_config.judge_fallback}" if clipper_config.judge_fallback else " (no fallback)",
                )
            # Clip-generation defaults from Settings > Clip Generation.
            if settings.CLIP_MIN_DURATION:
                clipper_config.min_duration_s = settings.CLIP_MIN_DURATION
            if settings.CLIP_MAX_DURATION:
                clipper_config.max_duration_s = settings.CLIP_MAX_DURATION
            clipper_config.ideal_duration_s = max(
                clipper_config.min_duration_s,
                min(clipper_config.max_duration_s,
                    (clipper_config.min_duration_s + clipper_config.max_duration_s) // 2))
            clipper_config.max_clips = settings.CLIP_COUNT
            if settings.CLIP_PREFERRED_SUBJECTS:
                clipper_config.preferred_subjects = settings.CLIP_PREFERRED_SUBJECTS
            if settings.CLIP_AVOID_SUBJECTS:
                clipper_config.avoid_subjects = settings.CLIP_AVOID_SUBJECTS
            clipper_config.discovery_prompt = settings.CLIP_DISCOVERY_PROMPT
            clip_extractor = ClipExtractor(
                video_path=video_path,
                perception=perception,
                plan=reframer_plan,
                config=clipper_config,
                transcript_segments=perception.transcript_segments,
            )

            # ── Live progress for clip extraction (80 → 97 %) ──
            # Without this callback the pipeline sits at 80 %
            # "Detecting viral clip candidates..." for 2-5 minutes while
            # the clipper runs its CPU signal scan, the VLM discovery
            # passes, the judge loop, and the export step. The UI
            # reports that as "stuck at 80 %" (or, when the manual
            # generate-clips heartbeat at clips.py:1047 is also running,
            # "stuck at 89 %"). The clipper already reports
            # internal progress as a 0-1 fraction via its run()
            # ``on_progress`` callback — we just have to relay it
            # back to the main pipeline.
            _loop = asyncio.get_running_loop()
            _last_clipper_pct = [80]  # mutable cell for the closure

            def _clipper_progress(frac, message=None):
                # resolve_clip_progress maps frac→80-97 %% forward-only and
                # decides whether to emit. A per-clip ``message`` ("Exporting clip
                # k/N …") always emits so the long export tail keeps the activity
                # log + stuck-timer alive; a plain fraction emits only on advance.
                res = resolve_clip_progress(frac, message, _last_clipper_pct[0])
                if res is None:
                    return
                pct, label = res
                _last_clipper_pct[0] = pct
                # Once we're in the export tail, name the keepalive "clip export"
                # so a gap between two slow encodes doesn't read as "Still
                # processing... (clip detection …)" while clips are clearly
                # being written.
                _hb_label = "clip export" if str(label).lstrip().startswith("Exporting") else ""
                try:
                    asyncio.run_coroutine_threadsafe(
                        _update_progress(
                            job_id, JobStatus.DETECTING_CLIPS, pct, label,
                            heartbeat_label=_hb_label,
                        ),
                        _loop,
                    )
                except Exception:
                    pass  # best-effort — never break clip extraction

            def _persist_candidates(final_candidates):
                # Snapshot the RANKED clips to the DB before the long export loop
                # so a container death mid-export (frequent on this box) keeps the
                # clip LIST — the user still sees the clips and can re-export
                # individually — instead of losing all of them and seeing "No
                # clips detected". The final enriched persist overwrites this on a
                # clean finish. Best-effort, runs on the clipper thread.
                try:
                    _snap = to_fez_clips(final_candidates)
                    _snap_dicts = [c.model_dump() if hasattr(c, "model_dump") else c
                                   for c in _snap]
                    if _snap_dicts:
                        asyncio.run_coroutine_threadsafe(
                            database.update_job_status(job_id, clips=_snap_dicts),
                            _loop,
                        )
                        logger.info(
                            "[%s] Snapshotted %d clip candidate(s) before export "
                            "(crash-safe)", job_id, len(_snap_dicts))
                except Exception as _pc_err:
                    logger.debug("[%s] clip candidate snapshot skipped: %s", job_id, _pc_err)

            # Hard cap so clip detection can never hang the job indefinitely
            # (e.g. the VLM can't load + Replicate is rate-limited). The clipper
            # already trips a 429 circuit breaker and always has the signal-based
            # pass; this is the last-resort backstop — on timeout we continue
            # with no VLM clips rather than leaving the UI stuck.
            raw_clips = await asyncio.wait_for(
                asyncio.to_thread(clip_extractor.run, _clipper_progress, _persist_candidates),
                timeout=_SUMMARY_CLIP_TIMEOUT,
            )
            clips = to_fez_clips(raw_clips)
            # Flag the degraded path so the UI can say so: VLM discovery either
            # ran (vlm) or was unavailable/rate-limited → signal-only ranking.
            if clips:
                clip_discovery_mode = (
                    "vlm" if getattr(clip_extractor, "vlm_discovery_used", False)
                    else "signal_only"
                )
            if clip_discovery_mode == "signal_only":
                logger.info(
                    "[%s] Clip detection used signal-only ranking (VLM unavailable "
                    "or rate-limited)", job_id,
                )
            logger.info("[%s] Clip extraction produced %d clips", job_id, len(clips))

            # ── Per-clip reframe grading (user-accurate headline) ──
            # Viewers only watch the exported clips: grade each clip's window
            # and attach it, then log the duration-weighted aggregate — the
            # number that actually tracks what a user sees. The whole-video
            # ReframeReport (computed earlier) remains the diagnostic.
            if clips:
                try:
                    from backend.services.reframe_evaluator import evaluate_per_clip
                    _pairs, _clip_agg = await asyncio.to_thread(
                        evaluate_per_clip, reframer_plan, perception, clips)
                    for _c, _rep in _pairs:
                        _c_report = {
                            "grade": _rep.grade,
                            "grade_uncapped": _rep.grade_uncapped,
                            "overall_score": round(_rep.overall_score, 1),
                            "p10_window_score": _rep.p10_window_score,
                            "high_problems_per_min": _rep.high_problems_per_min,
                            "face_coverage_pct": round(_rep.face_coverage_pct, 1),
                            "problems_high": sum(
                                1 for p in _rep.problems
                                if p.get("severity") == "HIGH"),
                        }
                        # Clips arrive as FezClip objects OR plain dicts (the
                        # snapshot/resume path) — evaluate_per_clip reads via a
                        # tolerant getter, so the write-back must match.
                        if isinstance(_c, dict):
                            _c["reframe_report"] = _c_report
                        else:
                            _c.reframe_report = _c_report
                    # VLM spot-check: a human-proxy framing judgment on ~12
                    # cropped frames sampled from the exported clips. Kept as
                    # a SEPARATE calibration signal (vlm_framing_pct), never
                    # blended into the geometric score — a run with the VLM
                    # unavailable must grade identically to one with it.
                    _vlm_pct = None
                    try:
                        from backend.services.reframe_vlm_judge import (
                            vlm_spotcheck_framing)
                        if not _ollama_offline:
                            _vlm_pct = await vlm_spotcheck_framing(
                                video_path, reframer_plan, clips)
                    except Exception as _vj_err:
                        logger.info("[%s] VLM spot-check skipped: %s",
                                    job_id, _vj_err)
                    if _clip_agg and reframe_report is not None:
                        # The clip-weighted aggregate becomes part of the
                        # persisted job report (headline for the UI). The
                        # whole-video report was saved before clip extraction,
                        # so re-persist with the aggregate attached.
                        reframe_report["clip_weighted"] = _clip_agg
                        if _vlm_pct is not None:
                            reframe_report["vlm_framing_pct"] = _vlm_pct
                        await database.update_job_status(
                            job_id, reframe_report=reframe_report)
                except Exception as _cg_err:
                    logger.warning("[%s] Per-clip reframe grading skipped: %s",
                                   job_id, _cg_err)
        except asyncio.TimeoutError:
            logger.warning(
                "[%s] Clip detection exceeded %ds — continuing without clips "
                "(check VLM VRAM / Replicate rate limits).",
                job_id, _SUMMARY_CLIP_TIMEOUT,
            )
            clips = []
        except Exception as _ce:
            logger.exception("[%s] Clip extraction failed: %s", job_id, _ce)
            clips = []

    # ── Join the concurrent summary (cloud-editorial path) ──
    # Auto-SEO below reads job.summary for prompt context, and the COMPLETE
    # save persists ``summary`` — both need the task finished. On the
    # sequential (local-editorial) path this is a no-op.
    if _summary_task is not None:
        try:
            summary = await _summary_task
        except Exception as _st_err:
            logger.warning("[%s] Concurrent summary task failed (%s) — "
                           "falling back to transcript summary", job_id, _st_err)
            try:
                summary = VideoSummary(**build_summary_from_transcript(
                    _summary_transcript, scenes))
            except Exception:
                summary = None

    # ── Post-clip translation finishers (caption refresh + Auto-SEO) ──
    # These need the clips, so they run here — AFTER extraction. They can never
    # block or skip translation, which already ran above the clip stage. The
    # in-process ``clips`` is threaded as the fallback for the DB-round-trip-empty
    # case. Best-effort: a failure here never aborts the finalize.
    # Auto-SEO deferral: the per-clip, per-platform SEO LLM calls are pure
    # metadata on already-final clips — by default they now run AFTER the
    # COMPLETE save (background) instead of holding the job out of COMPLETE
    # for minutes. The cheap caption refresh stays inline so the Viral Clips
    # cards are in the target language at COMPLETE.
    _defer_seo = bool(getattr(settings, "SEO_AFTER_COMPLETE", True))
    try:
        _final_clips = await _run_post_clip_followups(
            job_id, orchestrator, _pp_result, clips, run_seo=not _defer_seo)
        # Prefer the in-process result (target-language caption/hook/title + SEO)
        # — the DB round-trip reads back 0 clips during post-processing, and
        # falling back to it would ship the stale source-language list. Only use
        # the DB reload when the followups returned nothing.
        if _final_clips:
            clips = _final_clips
        else:
            _pp_after = await database.load_job(job_id)
            if _pp_after is not None and getattr(_pp_after, "clips", None):
                clips = [
                    c.model_dump() if hasattr(c, "model_dump") else c
                    for c in _pp_after.clips
                ]
    except Exception as _fu_err:
        logger.warning(
            "[%s] Post-clip follow-ups failed (non-fatal): %s",
            job_id, _fu_err, exc_info=True,
        )

    # ── Final save ──
    cancel_check()
    _analysis_seconds = round(_time.monotonic() - _pipeline_start, 1)

    # ── Aggregate the analysis spend ──
    # Orchestrator tracks per-provider token usage (OpenRouter,
    # Anthropic, Gemini, Groq) and translates that to USD via its
    # _COST_PER_1K_TOKENS table; the clipper carries the Replicate
    # estimate from the VideoLLaMA3 chunks. Both are best-effort
    # estimates — Replicate's real billing lines up within a few
    # cents of the per-chunk multiplier we use.
    _total_cost_usd = 0.0
    _cost_breakdown = {}
    try:
        # Prefer the process-wide OpenRouter session tally for THIS job — it
        # covers translation + summary + SEO + the clip judge, which the
        # orchestrator's own per-provider estimate misses (that's why the cost
        # used to read as Replicate-only). Fall back to the orchestrator estimate
        # for non-OpenRouter setups.
        from backend.services.providers.openrouter_provider import OpenRouterProvider
        _llm_cost = float(OpenRouterProvider.session_cost() or 0.0)
        if _llm_cost <= 0:
            _llm_cost = float(orchestrator.estimate_cost() or 0.0)
        _total_cost_usd += _llm_cost
        if _llm_cost > 0:
            _cost_breakdown["llm"] = round(_llm_cost, 4)
    except Exception:
        pass
    try:
        _rep_cost = float(getattr(clip_extractor, "total_cost_usd", 0.0) or 0.0)
        _total_cost_usd += _rep_cost
        if _rep_cost > 0:
            _cost_breakdown["replicate"] = round(_rep_cost, 4)
    except Exception:
        pass
    _total_cost_usd = round(_total_cost_usd, 4)

    # NOTE: translate + polish (``_background_post_processing``) now runs ABOVE,
    # BEFORE clip extraction — so a clip-stage failure can never bypass it — and
    # the clip-dependent caption refresh + Auto-SEO already ran in
    # ``_run_post_clip_followups`` after the clip stage. The translated track
    # (translated_transcript) + transcript_readability + translation_status are
    # already persisted and are preserved through the COMPLETE save by
    # ``_persist_complete_job``'s load→merge (they are not in _complete_fields).

    # Enter the finalization window: from here on, no progress relay may
    # write a non-terminal status (see _finalizing_jobs / _update_progress).
    _finalizing_jobs.add(job_id)
    await _update_progress(job_id, JobStatus.DETECTING_CLIPS, 98, "Saving results...")

    # Coerce ``to_fez_clips`` dicts → ClipCandidate models before the
    # COMPLETE save. ``update_job_status`` calls ``setattr(job, 'clips',
    # value)`` without ``validate_assignment``, so a raw list[dict] in
    # the typed list[ClipCandidate] field triggers
    # ``PydanticSerializationUnexpectedValue`` during the next
    # ``model_dump`` and — observed in production on a JA→EN job — can
    # leave the persisted ``status`` field stuck on ``detecting_clips``
    # despite this call passing ``status=COMPLETE``. Symptom: UI shows
    # "Finalizing clip detection..." indefinitely because the disk
    # round-trip skipped the status update. Pre-coercion eliminates the
    # warning path entirely.
    from backend.models import ClipCandidate as _ClipModel
    _clip_models = []
    for _c in (clips or []):
        if isinstance(_c, _ClipModel):
            _clip_models.append(_c)
        elif isinstance(_c, dict):
            try:
                _clip_models.append(_ClipModel(**_c))
            except Exception as _coerce_err:
                logger.warning(
                    "[%s] Failed to coerce clip dict to ClipCandidate (%s) — saving raw",
                    job_id, _coerce_err,
                )
                _clip_models.append(_c)
        else:
            _clip_models.append(_c)

    # Coerce scenes + transcript to their models too (clips already are).
    # Raw list[dict] in a typed list[Model] field triggers
    # PydanticSerializationUnexpectedValue on model_dump — and, with numpy
    # values from the reframer (np.float32 precise_x, np.int64 face_count)
    # bypassing SceneDescription's before-validator, can corrupt the round
    # trip so the status reverts. Validating here runs the sanitizers and
    # guarantees a clean, JSON-safe payload.
    from backend.models import SceneDescription as _SceneModel
    from backend.models import TranscriptSegment as _TSegModel

    def _coerce_list(rows, model):
        out = []
        for r in (rows or []):
            if isinstance(r, model):
                out.append(r)
            elif isinstance(r, dict):
                try:
                    out.append(model(**r))
                except Exception:
                    out.append(r)
            else:
                out.append(r)
        return out

    _scene_models = _coerce_list(scenes, _SceneModel)
    _transcript_models = _coerce_list(transcript, _TSegModel)

    # The full COMPLETE payload, kept in one dict so the verify-retry below
    # can re-issue *everything* (not just status) if the first save didn't
    # round-trip. Re-saving status alone — the previous behaviour — left the
    # job COMPLETE but with empty summary/clips/transcript, which the UI
    # renders as a permanent "Generating summary..." spinner with no clips.
    _complete_fields = dict(
        status=JobStatus.COMPLETE,
        progress=100,
        progress_message=f"Analysis complete — {len(_clip_models)} clips, {len(scenes)} scenes",
        summary=summary,
        scenes=_scene_models,
        transcript=_transcript_models,
        clips=_clip_models,
        clip_discovery_mode=clip_discovery_mode,
        analysis_duration_seconds=_analysis_seconds,
        estimated_cost_usd=_total_cost_usd,
        cost_breakdown=_cost_breakdown,
        default_layout_mode="single",
        # Clear the auto-resume attempt counter now the run finished, so a later
        # unrelated re-analyze that gets interrupted starts its budget fresh.
        resume_attempts=0,
    )
    # Robust, self-diagnosing finalization. The plain update_job_status was
    # observed to silently NOT persist the COMPLETE payload (status stayed
    # detecting_clips, clips=0) even with no exception and no concurrent status
    # writer — and even an immediate full-payload retry failed. To remove every
    # failure mode at once we write the job.json DIRECTLY to the canonical path
    # (bypassing the load→merge→save abstraction, the job.job_id-derived save
    # path, and the aiofiles large-write path), force the correct job_id,
    # surface any serialization error, verify against the RAW on-disk bytes,
    # and retry.
    _persisted = await _persist_complete_job(job_id, _complete_fields)
    if not _persisted:
        logger.error(
            "[%s] COMPLETE finalization could NOT persist after retries — "
            "job will appear stuck; see preceding finalize logs for cause", job_id)

    await broadcast_ws(job_id, {
        "type": "complete",
        "status": JobStatus.COMPLETE.value,
        "message": "Analysis complete",
        "progress": 100,
    })
    logger.info(
        "[%s] Pipeline complete in %.1fs — %d clips, %d scenes, %d transcript segments",
        job_id, _analysis_seconds, len(_clip_models), len(scenes), len(transcript),
    )

    # ── Deferred Auto-SEO (after COMPLETE) ──
    # Runs the per-clip SEO copy generation in the background and re-persists
    # the clip list when done. The job is already COMPLETE with final clips
    # and target-language captions; this only fills in SEO metadata. Guarded
    # against the job being deleted mid-task.
    if _defer_seo and _persisted and _clip_models:
        async def _post_complete_seo():
            try:
                _seo_final = await _auto_seo_followup(
                    job_id, orchestrator, _pp_result or {},
                    list(_clip_models), list(_clip_models))
                if not _seo_final:
                    return
                if await database.load_job(job_id) is None:
                    return  # job deleted while SEO ran
                from backend.models import ClipCandidate as _CM
                _coerced = []
                for _c in _seo_final:
                    if isinstance(_c, _CM):
                        _coerced.append(_c)
                    elif isinstance(_c, dict):
                        try:
                            _coerced.append(_CM(**_c))
                        except Exception:
                            _coerced.append(_c)
                    else:
                        _coerced.append(_c)
                await database.update_job_status(job_id, clips=_coerced)
                await broadcast_ws(job_id, {
                    "type": "clips_refreshed",
                    "message": "Clip SEO copy ready",
                })
            except Exception as _ps_err:
                logger.warning(
                    "[%s] Post-COMPLETE Auto-SEO failed (non-fatal): %s",
                    job_id, _ps_err)
            finally:
                # Vocal-separation gap recovery AFTER SEO (both post-COMPLETE,
                # serialized so their GPU work never overlaps): fill music-
                # buried transcript holes additively, then refresh the UI.
                try:
                    await _post_complete_gap_recovery(job_id, orchestrator)
                except Exception as _gr_err:
                    logger.warning(
                        "[%s] Post-COMPLETE gap recovery failed (non-fatal): %s",
                        job_id, _gr_err)
                # This was the job's LAST Companion work — tell it the job is
                # truly over so its 20s-grace free unloads the models now,
                # instead of them sitting resident until the idle reaper
                # eventually wins against UI/registry polling.
                try:
                    from backend.services import companion_progress as _cp
                    _cp.job_ended(job_id)
                except Exception:
                    pass
        try:
            _seo_task = asyncio.get_running_loop().create_task(_post_complete_seo())
            _BACKGROUND_TASKS.add(_seo_task)
            _seo_task.add_done_callback(_BACKGROUND_TASKS.discard)
            logger.info(
                "[%s] Auto-SEO deferred to background — job is COMPLETE; "
                "clip SEO copy will fill in shortly", job_id)
        except RuntimeError:
            pass
    elif _persisted:
        # No deferred-SEO task (inline SEO, or a job with no clips) — the gap
        # recovery + final Companion job-ended signal still need a home.
        async def _post_complete_recovery_only():
            try:
                await _post_complete_gap_recovery(job_id, orchestrator)
            except Exception as _gr_err:
                logger.warning(
                    "[%s] Post-COMPLETE gap recovery failed (non-fatal): %s",
                    job_id, _gr_err)
            finally:
                try:
                    from backend.services import companion_progress as _cp
                    _cp.job_ended(job_id)
                except Exception:
                    pass
        try:
            _gr_task = asyncio.get_running_loop().create_task(
                _post_complete_recovery_only())
            _BACKGROUND_TASKS.add(_gr_task)
            _gr_task.add_done_callback(_BACKGROUND_TASKS.discard)
        except RuntimeError:
            pass
    # NOTE: translate + polish (``_background_post_processing``) ran on the
    # critical path BEFORE clip extraction (decoupled so a clip-stage failure
    # cannot bypass it), and the clip-dependent caption refresh + Auto-SEO ran
    # right after the clip stage. The translated/polished transcript, refreshed
    # clips and translation_status are already persisted and reflected in (or
    # preserved through) this COMPLETE save. It is no longer a fire-and-forget
    # task (that task was being lost on this deployment, leaving non-English jobs
    # stuck at detecting_clips with an un-translated transcript).
