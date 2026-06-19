from typing import AsyncGenerator

from loguru import logger
from openai import BadRequestError
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.services.settings import assert_given


class KokoroTTSService(OpenAITTSService):
    """OpenAI-kompatibler TTS-Service für Kokoro FastAPI.

    Identisch mit OpenAITTSService, aber ohne Validierung gegen die
    OpenAI-Stimmliste — Kokoro nutzt eigene Voice-IDs wie 'af_heart'.
    """

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")
        voice = assert_given(self._settings.voice)
        if voice is None:
            yield ErrorFrame(error="Kokoro TTS: voice must be specified")
            return

        try:
            create_params = {
                "input": text,
                "model": self._settings.model,
                "voice": voice,
                "response_format": "pcm",
            }

            if self._settings.speed:
                create_params["speed"] = self._settings.speed

            async with self._client.audio.speech.with_streaming_response.create(
                **create_params
            ) as r:
                if r.status_code != 200:
                    error = await r.text()
                    logger.error(f"{self} TTS error (status: {r.status_code}): {error}")
                    yield ErrorFrame(error=f"Kokoro TTS error (status: {r.status_code})")
                    return

                await self.start_tts_usage_metrics(text)

                async for chunk in r.iter_bytes(self.chunk_size):
                    if len(chunk) > 0:
                        await self.stop_ttfb_metrics()
                        yield TTSAudioRawFrame(chunk, self.sample_rate, 1, context_id=context_id)

        except BadRequestError as e:
            yield ErrorFrame(error=f"Kokoro TTS BadRequest: {e}")
