import io
import logging
import os
import tempfile

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("nemo-asr")

app = FastAPI(title="NeMo ASR Server")

_model = None
ASR_MODEL = os.getenv("ASR_MODEL", "nvidia/stt_de_conformer_ctc_large")


@app.on_event("startup")
async def load_model():
    global _model
    log.info("Lade NeMo ASR Modell: %s", ASR_MODEL)
    import nemo.collections.asr as nemo_asr

    _model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(ASR_MODEL)
    _model.eval()
    log.info("NeMo ASR Modell geladen.")


@app.get("/health")
async def health():
    return {"status": "ok" if _model is not None else "loading"}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Transkribiert eine WAV-Audiodatei (16 kHz, mono, PCM16) zu Text."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Modell wird noch geladen")

    raw = await audio.read()

    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ungültiges Audioformat: {e}")

    if data.ndim > 1:
        data = data.mean(axis=1)

    if sr != 16000:
        # Einfaches Resampling via numpy-Interpolation
        target_len = int(len(data) * 16000 / sr)
        data = np.interp(
            np.linspace(0, len(data) - 1, target_len),
            np.arange(len(data)),
            data,
        ).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, data, 16000, subtype="PCM_16")
        tmp_path = tmp.name

    try:
        result = _model.transcribe([tmp_path])
        text = result[0] if isinstance(result[0], str) else result[0].text
    except Exception as e:
        log.error("Transkriptions-Fehler: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)

    log.info("Transkription: %r", text)
    return JSONResponse({"text": text})
