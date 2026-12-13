# ClipAI on CPU

Audited from `jyoung2000/61` at `c4fc52b`. The standalone target runs the web UI,
API, FFmpeg and local inference in one container. It skips the Companion
installer stages, CUDA wheels and default Ollama service. The existing
GPU and bundled configurations remain available.

## Start

Run these commands from the source directory with Docker Desktop running.

```sh
docker compose -f docker-compose.cpu.yml up -d --build app
docker compose -f docker-compose.cpu.yml ps
```

If you have the saved image, use `docker load -i clipai-standalone.tar` and
`docker compose -f docker-compose.cpu.yml up -d --no-build app` instead.
Open [ClipAI](http://127.0.0.1:1353). On a new install sign in as `Jadmin`
using `data/auth/initial-admin-password.txt`, then change the password.
Changing it removes the file. Alternatively set `CLIPAI_ADMIN_PASSWORD` in
your private environment before first startup. Upgrades preserve existing
accounts. Change the old shared admin password if it is still in use.
Keep `data/auth` private and include it when backing up the bind-mounted data.
The API key is available to an administrator in Settings. The MCP endpoint
is `/mcp/` and requires a bearer key.

The default port is loopback-only. To change it, set `CLIPAI_PORT` in a
local `.env`. Stop using `docker compose -f docker-compose.cpu.yml down`.
Keep the volumes when stopping. They hold downloaded models. Allow room
for the image, transient build layers, media, exports and model weights.
On Docker Desktop the Linux disk can use space on a different drive from
the video files.

## Model choices and resource limits

Whisper, local translation pairs, alignment and speaker models can require
network access on first use. Some models need credentials. Basic local
transcription, clipping and export work without the Companion or an LLM.
To use local English to Spanish translation, set `TRANSLATION_ENGINE=opus-mt`
and `TRANSLATION_PREFER_LLM=false` in `.env`. Language pair availability
varies. Selecting local speech does not disable every cloud integration.
For LLM-based highlights, scoring or summaries, configure a provider.
To run a local LLM server, start with `--profile ollama` before `up`, pull
the desired model into that service and select it in Settings. The optional
server shares the app network and listens on its private loopback at
`http://127.0.0.1:11434`. Set `OLLAMA_HOST` for a separate server.
`SELF_HOSTED_MODE=true` selects local backends for engines set to auto.
After editing `.env`, run the Compose up command again.

| Setting | CPU behavior |
| --- | --- |
| `WHISPER_CPU_BATCH_SIZE=8` | Reduce for tighter memory limits. |
| `WHISPER_CPU_KEEP_ALIVE_S=120` | Keep one model warm between jobs. Zero releases after use. Memory pressure can shorten reuse. |
| `FFMPEG_THREADS=4` | Limit CPU encoding threads per process. |
| `NMT_CT2_INTER_THREADS=0` and `NMT_CT2_INTRA_THREADS=0` | Divide the available CPU budget automatically. |
| `CLIP_EXPORT_STREAM_COPY=true` | Allow quick preview cuts. Turn off to re-encode previews. Unfiltered final exports use a separate copy path. |
| `WHISPER_BATCHED_TIMESTAMPS=false` | Test true for finer cue boundaries before adopting on multilingual material. |
| `WHISPER_PRECONDITION_NORMALIZER=loudnorm` | `dynaudnorm` is faster on the test fixture but changes the signal. Compare quiet and noisy dialogue before switching. |
| `PIPELINE_REUSE_JOB_AUDIO=false` | Opt in to reuse validated PCM for additional passes. Preprocessing can affect voice cues. |

## What changed

- The exporter keeps important cut and hold points under the FFmpeg
  expression limit. Animated zoom now uses a fixed output canvas. Failed
  renders leave the previous file in place. Early exports probe the source
  before analysis has saved the dimensions. The probe accounts for phone
  rotation metadata. MP4 edits keep off-keyframe
  cuts from inheriting a long leading delay. Stream copy can still retain
  AAC packet padding or require a player that honors edit lists.
- Audio analysis reads bounded blocks. Low-confidence retries read only the
  relevant PCM window. Translation windows use the native sample units.
  Local VAD parameters match the installed faster-whisper interface.
- OPUS decodes the target vocabulary. Repeat protection preserves dialogue
  separated in time. Rerunning speech on a completed job replaces subtitle
  tracks together and preserves clips, exports and existing speaker labels.
- When the configured Ollama host is offline the job skips additional
  model checks and optional framing requests. The geometric framing
  score remains available. Signal-based ranking can still select clips.
- The CPU build installs one headless OpenCV package. `pip check` still flags
  the GUI OpenCV dependencies of MediaPipe and Ultralytics, plus JAX and
  JAXlib for MediaPipe. The CPU runtime exercised FaceMesh and YOLO on a
  blank frame. That checks execution only. Training and other APIs requiring
  the omitted dependencies were outside this check.

## Measurements and reproduction

Use a copy of a representative audio sample, replacing `JOB` with the job ID.

```sh
docker compose -f docker-compose.cpu.yml exec -T app python -m backend.scripts.bench_whisper_cpu /data/uploads/JOB/audio.wav --out /data/outputs/bench --models small --language en
```

This writes timing, process memory and cue details for each batch, beam and
timestamp mode. Protect the output as transcript data. Compare wording,
timing and speaker switches against a human reference.

On a synthetic 16.7 second English sample with small INT8, batch 8 and beam 5,
batched decoding produced one cue in 1.84 seconds with timestamp tokens off
and six in 1.74 seconds with them on. One CPU rerun with alignment and
English to Spanish translation took 10.13 seconds cold and 7.05 seconds warm
with model files cached. Six retries on a 60 second test file took 9.02
seconds before and 8.63 seconds after windowing, with identical text.
These short checks do not establish long-video speed or multilingual accuracy.

A 24 fps H.264/AAC cut from 1.25 to 5.25 seconds previously reported 5.3
seconds. The revised copy produced 4.0 seconds of video and about 4.06
seconds of audio. Vertical 720x1280 and captioned square 720x720 encodes
were 4.0 seconds. Playback at 1.25x yielded about 3.21 seconds. The audit
used synthetic footage. Check subject tracking on representative footage
before adjusting detector or smoothing settings.
