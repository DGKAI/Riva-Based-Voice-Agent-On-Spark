# VoiceBot

A local, private English voice assistant running entirely on-device. Built with [Pipecat 1.4.0](https://github.com/pipecat-ai/pipecat), optimized for NVIDIA DGX Spark (GB10 Grace Blackwell, ARM64).

## Architecture

```
Browser (WebRTC)
    │
    ▼
nginx (HTTPS :3443)
    │  /offer, /ice  (reverse proxy)
    ▼
pipecat-bot (host network :7860)
    │
    ├─ VAD      SileroVADAnalyzer
    ├─ STT      NeMo stt_en_fastconformer_ctc_large  →  nemo-asr :8765
    ├─ LLM      vLLM / Qwen2.5-7B-Instruct           →  vllm :8000
    └─ TTS      Kokoro FastAPI (af_heart voice)       →  kokoro-tts :8880
```

All inference runs locally — no API keys, no cloud calls (except HuggingFace model download on first start).

## Services

| Service | Image / Build | Port | Purpose |
|---|---|---|---|
| `vllm` | `vllm/vllm-openai:latest` | 8000 | LLM inference (OpenAI-compatible) |
| `kokoro-tts` | `ghcr.io/remsky/kokoro-fastapi-gpu:latest` | 8880 | TTS synthesis (OpenAI-compatible) |
| `nemo-asr` | local build | 8765 | English ASR (NeMo HTTP server) |
| `pipecat-bot` | local build | 7860 | Voice pipeline + WebRTC signaling |
| `web-ui` | local build (nginx) | 3443 (HTTPS) | Browser UI |

## Quick Start

### 1. Prerequisites

- Docker with NVIDIA Container Toolkit
- A HuggingFace account with access to [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set HF_TOKEN and LLM_MODEL
```

### 3. Start

```bash
docker compose up -d
```

First start downloads models (~10 GB). vLLM takes up to 10 minutes to become healthy.

Check status:
```bash
docker compose ps
docker logs voicebot-vllm --tail 20 -f
```

### 4. Use

Open **`https://<host-ip>:3443`** in your browser. Accept the self-signed certificate warning, then click **Connect**.

> The UI uses HTTPS because browsers block microphone access on plain HTTP for non-localhost origins.

## Configuration

All tuneable settings live in `.env`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | HuggingFace token (required) |
| `LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Model to load in vLLM |
| `LLM_MAX_CONTEXT` | `4096` | Max context length |
| `LLM_GPU_UTIL` | `0.4` | GPU memory fraction for vLLM |
| `TTS_VOICE` | `af_heart` | Kokoro voice ID |
| `TTS_SAMPLE_RATE` | `24000` | TTS output sample rate |

> `ASR_MODEL` and `SYSTEM_PROMPT` are hardcoded in `docker-compose.yml` to prevent accidental German overrides from `.env`.

## Codebase

```
services/
├── nemo-asr/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── server.py               FastAPI wrapper around NeMo ASR
├── pipecat-bot/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── bot.py                  Pipeline, WebRTC signaling, FastAPI app
│   └── services/
│       ├── nemo_stt_service.py Batch STT: buffers audio per VAD segment
│       └── kokoro_tts_service.py  OpenAI TTS with Kokoro voice validation bypass
└── web-ui/
    ├── Dockerfile              nginx + self-signed TLS cert (generated at build)
    ├── nginx.conf              HTTPS, reverse-proxy /offer + /ice to pipecat-bot
    └── static/
        ├── index.html
        ├── app.js              WebRTC connect/disconnect, audio visualizer
        └── style.css
```

## Key Design Decisions

**`pipecat-bot` uses `network_mode: host`**
WebRTC ICE candidates contain the container's IP. With bridge networking, that's a Docker-internal IP (`172.x.x.x`) unreachable from the LAN. Host networking makes the bot advertise the real machine IP.

**Batch STT instead of streaming**
NeMo's HTTP API is request/response, not streaming. `NeMoSTTService` buffers PCM audio between `VADUserStartedSpeakingFrame` and `VADUserStoppedSpeakingFrame`, then sends one WAV request per utterance.

**`KokoroTTSService` subclasses `OpenAITTSService`**
Kokoro uses its own voice identifiers (`af_heart`, `bm_lewis`, etc.) that aren't in OpenAI's `VALID_VOICES` list. The subclass overrides `run_tts` to skip that validation.

**`InterruptionHandler` for barge-in**
Pipecat 1.4.0 removed the old `allow_interruptions` flag. Interruptions now require pushing `InterruptionWorkerFrame` upstream. `InterruptionHandler` sits right after `VADProcessor` and does exactly that when speech starts.

**vLLM `--enforce-eager`**
Disables `torch.compile` / Inductor, which takes 10–30 minutes on first run. Trades some throughput for fast startup.

## Troubleshooting

**504 on connect** — pipecat-bot is not responding. Check `docker logs voicebot-pipecat`.

**No audio response** — Check that all three backend services are healthy:
```bash
curl http://localhost:8000/health   # vLLM
curl http://localhost:8880/health   # Kokoro
curl http://localhost:8765/health   # NeMo ASR
```

**Microphone blocked** — Must use HTTPS (`https://` not `http://`). Browser security policy blocks `getUserMedia` on plain HTTP for non-localhost.

**vLLM stuck unhealthy** — Normal on first boot while loading the model. Wait up to 10 minutes.
