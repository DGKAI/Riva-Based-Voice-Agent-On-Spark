"""
Pipecat Voice-Bot — pipecat 1.4.0 API
──────────────────────────────────────
Stack:
  - SmallWebRTCTransport  (local WebRTC, no Daily.co)
  - NeMoSTTService        (English ASR via NeMo HTTP server)
  - OpenAILLMService      (vLLM OpenAI-compatible API)
  - KokoroTTSService      (Kokoro FastAPI OpenAI-compatible TTS)
  - SileroVADAnalyzer     (VAD via VADProcessor)
  - InterruptionHandler   (stops TTS when user starts speaking)

HTTP signaling: POST /offer → SDP answer
"""

import asyncio
import os
import traceback
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InterruptionWorkerFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from services.kokoro_tts_service import KokoroTTSService
from services.nemo_stt_service import NeMoSTTService

# ── Configuration ─────────────────────────────────────────────────────────────
VLLM_URL      = os.getenv("VLLM_URL",      "http://vllm:8000/v1")
LLM_MODEL     = os.getenv("LLM_MODEL",     "voicebot-llm")
KOKORO_URL    = os.getenv("KOKORO_URL",    "http://kokoro-tts:8880/v1")
TTS_VOICE     = os.getenv("TTS_VOICE",     "af_heart")
TTS_RATE      = int(os.getenv("TTS_SAMPLE_RATE", "24000"))
NEMO_URL      = os.getenv("NEMO_ASR_URL",  "http://nemo-asr:8765")
BOT_HOST      = os.getenv("BOT_HOST",      "0.0.0.0")
BOT_PORT      = int(os.getenv("BOT_PORT",  "7860"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a friendly voice assistant. Always respond in English only. "
    "Keep answers short and clear. Never switch to another language.",
)


# ── Processors ────────────────────────────────────────────────────────────────

class InterruptionHandler(FrameProcessor):
    """Sends InterruptionWorkerFrame upstream when user starts speaking.

    Causes PipelineWorker to inject InterruptionFrame into the pipeline,
    which stops any in-progress TTS synthesis immediately.
    """

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self.push_frame(InterruptionWorkerFrame(), FrameDirection.UPSTREAM)
        await self.push_frame(frame, direction)


class UserContextAggregator(FrameProcessor):
    """Converts TranscriptionFrame → adds user message to LLMContext → emits LLMContextFrame."""

    def __init__(self, context: LLMContext):
        super().__init__()
        self._context = context

    async def process_frame(self, frame, direction: FrameDirection):
        from pipecat.frames.frames import TranscriptionFrame
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            logger.info("User: {!r}", frame.text)
            self._context.add_message({"role": "user", "content": frame.text})
            await self.push_frame(LLMContextFrame(context=self._context))
        else:
            await self.push_frame(frame, direction)


class AssistantContextAggregator(FrameProcessor):
    """Collects LLM text chunks and writes the complete response back to context."""

    def __init__(self, context: LLMContext):
        super().__init__()
        self._context = context
        self._response = ""

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame):
            self._response += frame.text
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._response.strip():
                logger.info("Bot: {!r}", self._response)
                self._context.add_message({"role": "assistant", "content": self._response})
            self._response = ""
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ── Pipeline ──────────────────────────────────────────────────────────────────

async def _run_pipeline(conn: SmallWebRTCConnection):
    """Creates and runs the Pipecat pipeline for a single WebRTC connection."""
    try:
        transport = SmallWebRTCTransport(
            conn,
            TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=TTS_RATE,
            ),
        )

        vad = VADProcessor(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(stop_secs=0.8),
            )
        )

        stt = NeMoSTTService(url=NEMO_URL)

        llm = OpenAILLMService(
            base_url=VLLM_URL,
            api_key="dummy",
            settings=OpenAILLMService.Settings(model=LLM_MODEL),
        )

        tts = KokoroTTSService(
            base_url=KOKORO_URL,
            api_key="dummy",
            settings=KokoroTTSService.Settings(voice=TTS_VOICE, model="kokoro"),
            sample_rate=TTS_RATE,
        )

        context = LLMContext(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}]
        )
        user_agg  = UserContextAggregator(context)
        asst_agg  = AssistantContextAggregator(context)
        interruptor = InterruptionHandler()

        pipeline = Pipeline([
            transport.input(),
            vad,
            interruptor,
            stt,
            user_agg,
            llm,
            tts,
            transport.output(),
            asst_agg,
        ])

        worker = PipelineWorker(pipeline)

        @transport.event_handler("on_client_connected")
        async def on_connected(t, client):
            logger.info("Client connected")

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(t, client):
            logger.info("Client disconnected")
            await worker.cancel()

        runner = WorkerRunner()
        runner.add_workers(worker)
        await runner.run()

    except Exception:
        logger.error("Pipeline error:\n{}", traceback.format_exc())


# ── FastAPI App ───────────────────────────────────────────────────────────────

webrtc_handler = SmallWebRTCRequestHandler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("VoiceBot started on port {}", BOT_PORT)
    yield
    await webrtc_handler.close()
    logger.info("VoiceBot stopped")


app = FastAPI(title="VoiceBot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/offer")
async def offer(request: Request):
    body = await request.json()
    webrtc_request = SmallWebRTCRequest.from_dict(body)

    async def start_pipeline(conn: SmallWebRTCConnection):
        asyncio.ensure_future(_run_pipeline(conn))

    answer = await webrtc_handler.handle_web_request(webrtc_request, start_pipeline)
    return JSONResponse(answer)


@app.post("/ice")
async def ice(request: Request):
    from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCPatchRequest
    body = await request.json()
    patch = SmallWebRTCPatchRequest(**body)
    await webrtc_handler.handle_patch_request(patch)
    return JSONResponse({"status": "ok"})


if __name__ == "__main__":
    uvicorn.run(app, host=BOT_HOST, port=BOT_PORT, log_level="info")
