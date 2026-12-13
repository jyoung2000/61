"""Exercise local Whisper in a short-lived process for the diagnostics page."""

import asyncio
import json
import sys


async def probe(audio_path: str, task: str) -> dict:
    from backend.config import settings

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "backend.scripts.whisper_probe", audio_path, task,
        settings.WHISPER_MODEL, str(settings.WHISPER_BEAM_SIZE),
        "gpu" if settings.GPU_ACCELERATION_ENABLED else "cpu",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        output, stderr = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode or not output.strip():
        raise RuntimeError(stderr.decode(errors="replace")[-400:] or "Whisper probe failed")
    return json.loads(output.splitlines()[-1])


if __name__ == "__main__":
    from backend.config import settings
    from backend.services.reframer_audio import AudioIntelligence

    path, task, model, beam, device = sys.argv[1:]
    settings.GPU_ACCELERATION_ENABLED = device == "gpu"
    ai = AudioIntelligence(model)
    if not ai.try_load(force_local=True):
        raise RuntimeError(f"Cannot load {model}")
    # Input is a generated tone. Disable VAD to exercise the actual decoder.
    segments, _ = ai.engine.transcribe(
        path, task=task, language="ja" if task == "translate" else "en",
        beam_size=int(beam), vad_filter=False, temperature=0)
    print(json.dumps({"device": ai.device_used.split("_")[0], "model": ai.model_name,
                      "texts": [s.text for s in segments]}))
