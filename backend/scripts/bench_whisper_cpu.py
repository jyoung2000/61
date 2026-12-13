"""Run with python -m backend.scripts.bench_whisper_cpu AUDIO.wav --out DIR."""

import argparse
import itertools
import json
from pathlib import Path
import statistics
import threading
import time
import wave

import numpy as np
import psutil

from backend.services.speech_coverage import local_vad_parameters
from backend.services.reframer_audio import _batched_decoding_kwargs, _vad_parameters


def read_clip(path, start, duration):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected the job's 16 kHz mono PCM16 audio.wav")
        if start < 0 or duration <= 0 or start * 16000 >= stream.getnframes():
            raise ValueError("Invalid start or duration")
        stream.setpos(int(start * 16000))
        raw = stream.readframes(int(duration * 16000))
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def run(model, samples, batch, beam, tokens, language):
    from faster_whisper import BatchedInferencePipeline

    engine = BatchedInferencePipeline(model=model)
    kwargs = _batched_decoding_kwargs(engine.transcribe)
    kwargs["without_timestamps"] = not tokens
    proc = psutil.Process()
    peak = proc.memory_info().rss
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.05):
            peak = max(peak, proc.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        start = time.perf_counter()
        segments, info = engine.transcribe(
            samples, batch_size=batch, beam_size=beam, language=language,
            vad_filter=True, vad_parameters=local_vad_parameters(_vad_parameters()), word_timestamps=True, **kwargs)
        cues = list(segments)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    durations = [s.end - s.start for s in cues]
    return {
        "seconds": round(elapsed, 3),
        "rtf": round(elapsed / (len(samples) / 16000), 4),
        "segments": len(cues),
        "median_s": round(statistics.median(durations), 3) if cues else 0,
        "rss_mib": round(max(peak, proc.memory_info().rss) / 2**20),
        "language": info.language,
        "transcript": [
            {"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
             "words": [{"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                       for w in s.words or []]} for s in cues],
    }


def main():
    from faster_whisper import WhisperModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--language")
    parser.add_argument("--models", nargs="+", default=["small", "large-v3-turbo"])
    parser.add_argument("--batch", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--beam", type=int, nargs="+", default=[2, 5])
    args = parser.parse_args()
    samples = read_clip(args.wav, args.start, args.duration)
    args.out.mkdir(exist_ok=True, parents=True)
    print("model batch beam timestamp_tokens seconds rtf segments median_s process_rss_mib")
    for name in args.models:
        model = WhisperModel(name, device="cpu", compute_type="int8")
        for batch, beam, tokens in itertools.product(args.batch, args.beam, (False, True)):
            data = run(model, samples, batch, beam, tokens, args.language)
            tag = f"{Path(name).name}-batch{batch}-beam{beam}-ts{int(tokens)}"
            data.update(model=name, start=args.start, duration=len(samples)/16000,
                        batch=batch, beam=beam, timestamp_tokens=tokens)
            (args.out / f"{tag}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
            print(name, batch, beam, tokens, *(data[k] for k in
                  ("seconds", "rtf", "segments", "median_s", "rss_mib")), flush=True)
        del model


if __name__ == "__main__":
    main()
