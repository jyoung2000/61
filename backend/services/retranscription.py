"""Audio-only reruns for completed jobs, using the current transcription engine."""

import asyncio
from bisect import bisect_right
import logging
import os
import wave

from backend import database
from backend.config import settings
from backend.models import JobStatus, TranscriptSegment
from backend.services.language_codes import normalize_lang_code
from backend.services.reframer_audio import AudioIntelligence, usable_job_wav
from backend.services.reframer_bridge import to_fez_transcript

logger = logging.getLogger(__name__)


def locate_audio_path(job):
    """Prefer a complete job WAV. A pruned WAV can be recovered from the video."""
    wav = os.path.join(database._job_dir(job.job_id), "audio.wav")
    video = job.file_path
    if usable_job_wav(wav, video):
        return wav
    return video if os.path.isfile(video) else None


def _decode(job, path):
    engine = AudioIntelligence(settings.WHISPER_MODEL)
    if not engine.try_load():
        raise RuntimeError("Whisper could not be loaded")
    duration_ms = round(job.duration * 1000)
    audio = path if path != job.file_path else None
    if audio:
        with wave.open(audio, "rb") as f:
            duration_ms = round(f.getnframes() * 1000 / f.getframerate())
    result = engine.transcribe(job.file_path, duration_ms, language=job.language or "auto",
                               audio_path_override=audio)
    segments = result.get("segments") or []
    if not segments:
        raise ValueError("No speech was recovered. Previous transcripts retained.")

    # Preserve prior speaker identities (including manual speaker edits).
    # New diarization can renumber speakers, invalidating existing name maps.
    previous = sorted(job.transcript or [], key=lambda row: row.start)
    timeline = {}
    if not previous and settings.DIARIZATION_ENABLED:
        try:
            from backend.services.reframer_diarizer import SpeakerDiarizer
            diarizer = SpeakerDiarizer()
            if diarizer.try_load():
                timeline = diarizer.diarize(path, duration_ms)
            if not timeline and settings.LOCAL_DIARIZATION_ENABLED:
                from backend.services.local_diarizer import LocalEmbeddingDiarizer
                local = LocalEmbeddingDiarizer()
                if local.is_available():
                    timeline = local.diarize(path, segments, duration_ms)
        except Exception as exc:
            logger.warning("Speaker identification unavailable: %s", exc)

    rows = [TranscriptSegment(**s) for s in to_fez_transcript(segments, timeline)]
    if not rows:
        raise ValueError("Whisper returned no usable cues. Previous transcripts retained.")
    if previous:
        starts = [s.start for s in previous]
        for row in rows:
            index = bisect_right(starts, (row.start + row.end) / 2) - 1
            if index >= 0 and previous[index].end > row.start:
                row.speaker = previous[index].speaker
    language = normalize_lang_code(result.get("language") or job.language)
    return rows, language


async def retranscribe_job(job_id):
    """Publish replacement tracks together. Never restart video analysis."""
    job = await database.load_job(job_id)
    path = locate_audio_path(job) if job else None
    if not path:
        raise FileNotFoundError("Source media unavailable")
    before = len(job.transcript or [])
    rows, source = await asyncio.to_thread(_decode, job, path)
    target = normalize_lang_code(job.subtitle_language or "")
    fields = {}
    task = "transcribe"
    if target and target not in ("auto", source):
        from backend.services.pipeline import translate_subtitles, recheck_translated_readability
        from backend.services.ai_orchestrator import AIOrchestrator

        await database.update_job_status(job_id, progress_message="Translating new subtitles…")
        translated, engine = await translate_subtitles(
            [s.model_copy(deep=True) for s in rows], source, target, video_path=path,
            orchestrator=AIOrchestrator() if settings.TRANSLATION_PREFER_LLM else None,
            job_id=job_id)
        if not translated:
            raise ValueError("Translation returned no cues. Previous transcripts retained.")
        fields["translated_raw_transcript"] = [s.model_copy(deep=True) for s in translated]
        fields["translated_transcript"] = recheck_translated_readability(translated)
        fields.update(translation_status="translated", translation_error=None)
        task = f"transcribe + {engine}"
    await database.update_job_status(
        job_id, status=JobStatus.COMPLETE, progress=100,
        progress_message=f"Retranscribed {len(rows)} cues", transcript=rows,
        raw_transcript=rows, **fields)
    return {"segments_before": before, "segments_after": len(rows), "task": task}
