"""OpenAI-compatible /v1/audio/transcriptions server."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from .asr import ASR, decode_audio
from .formats import to_srt, to_text, to_verbose_json, to_vtt

ALLOWED_LANGS = {"auto", "zh", "en", "ja", "ko", "yue"}
ALLOWED_FORMATS = {"json", "text", "srt", "verbose_json", "vtt"}

_asr: ASR | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _asr
    _asr = ASR()
    yield
    _asr = None


app = FastAPI(title="asr-on-mac", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": _asr is not None}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "sense-voice-small",
                "object": "model",
                "owned_by": "FunAudioLLM",
            }
        ],
    }


def _save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[1] or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="asr_")
    with os.fdopen(fd, "wb") as f:
        while chunk := file.file.read(1 << 20):
            f.write(chunk)
    return path


async def _do_transcribe(
    file: UploadFile,
    language: str,
    response_format: str,
):
    if _asr is None:
        raise HTTPException(503, "model not loaded yet")
    if language not in ALLOWED_LANGS:
        raise HTTPException(400, f"language must be one of {sorted(ALLOWED_LANGS)}")
    if response_format not in ALLOWED_FORMATS:
        raise HTTPException(400, f"response_format must be one of {sorted(ALLOWED_FORMATS)}")

    tmp_path = _save_upload(file)
    try:
        samples = decode_audio(tmp_path)
        if samples.size == 0:
            raise HTTPException(400, "audio is empty or failed to decode")
        segs = _asr.transcribe(samples, language=language)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    detected_lang = next((s.language for s in segs if s.language), language)

    if response_format == "text":
        return PlainTextResponse(to_text(segs))
    if response_format == "srt":
        return PlainTextResponse(to_srt(segs), media_type="application/x-subrip")
    if response_format == "vtt":
        return PlainTextResponse(to_vtt(segs), media_type="text/vtt")
    if response_format == "verbose_json":
        return JSONResponse(to_verbose_json(segs, detected_lang))
    return JSONResponse({"text": to_text(segs)})


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("sense-voice-small"),
    language: str = Form("auto"),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
    timestamp_granularities: Optional[list[str]] = Form(None),
):
    return await _do_transcribe(file, language, response_format)


# OpenAI also exposes /v1/audio/translations (translate to English).
# SenseVoice does not translate, so we just mirror the transcription
# behavior here for client compatibility.
@app.post("/v1/audio/translations")
async def translations(
    file: UploadFile = File(...),
    model: str = Form("sense-voice-small"),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
):
    return await _do_transcribe(file, "auto", response_format)
