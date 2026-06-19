import io
import wave
from typing import AsyncGenerator

import aiohttp
from loguru import logger
from pipecat.frames.frames import (
    AudioRawFrame,
    ErrorFrame,
    Frame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.settings import STTSettings
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.stt_service import STTService


def _pcm_to_wav(pcm: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class NeMoSTTService(STTService):
    """Batch NeMo ASR for pipecat 1.4.0.

    Buffers audio between VAD start/stop, then sends the complete
    utterance to the NeMo HTTP server for transcription.
    """

    def __init__(self, *, url: str = "http://nemo-asr:8765", **kwargs):
        super().__init__(
            settings=STTSettings(model=None, language=None),
            ttfs_p99_latency=1.5,
            **kwargs,
        )
        self._url = url.rstrip("/")
        self._audio_buffer = bytearray()
        self._is_speaking = False
        self._session: aiohttp.ClientSession | None = None

    async def start(self, frame):
        await super().start(frame)
        self._session = aiohttp.ClientSession()

    async def stop(self, frame):
        await super().stop(frame)
        if self._session:
            await self._session.close()
            self._session = None

    # Pipecat ruft run_stt() auf jedem AudioFrame auf — wir machen hier nichts,
    # da wir im Batch-Modus Audio puffern und bei VAD-Stop transkribieren.
    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        return
        yield  # noqa: unreachable — macht Generator-Signatur korrekt

    # Override: puffere Audio während der Nutzer spricht
    async def process_audio_frame(self, frame: AudioRawFrame, direction: FrameDirection):
        if self._is_speaking and frame.audio:
            self._audio_buffer.extend(frame.audio)

    async def _handle_vad_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        self._audio_buffer = bytearray()
        self._is_speaking = True
        await super()._handle_vad_user_started_speaking(frame)

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        self._is_speaking = False
        audio = bytes(self._audio_buffer)
        self._audio_buffer = bytearray()

        if audio and self._session:
            async for result_frame in self._transcribe(audio):
                if result_frame:
                    await self.push_frame(result_frame)

        await super()._handle_vad_user_stopped_speaking(frame)

    async def _transcribe(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        wav_bytes = _pcm_to_wav(audio)
        form = aiohttp.FormData()
        form.add_field("audio", wav_bytes, filename="audio.wav", content_type="audio/wav")

        try:
            async with self._session.post(
                f"{self._url}/transcribe",
                data=form,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error("NeMo ASR HTTP {}: {}", resp.status, body)
                    yield ErrorFrame(f"NeMo ASR error {resp.status}")
                    return

                result = await resp.json()
                text = result.get("text", "").strip()
                if text:
                    logger.debug("NeMo transcription: {!r}", text)
                    yield TranscriptionFrame(text=text, user_id="user", timestamp="")
                else:
                    yield None

        except aiohttp.ClientError as e:
            logger.error("NeMo ASR connection error: {}", e)
            yield ErrorFrame(str(e))
