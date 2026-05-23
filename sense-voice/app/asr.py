"""SenseVoice-Small wrapper via sherpa-onnx, with Silero VAD segmentation."""
from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ASR_MODEL_DIR = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
ASR_MODEL_FILE = ASR_MODEL_DIR / "model.int8.onnx"
TOKENS_FILE = ASR_MODEL_DIR / "tokens.txt"
VAD_FILE = MODELS_DIR / "silero_vad.onnx"

SAMPLE_RATE = 16000
# SenseVoice was trained on <=30s utterances; keep segments below that.
MAX_SEGMENT_SECONDS = 25.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    language: str = ""
    emotion: str = ""
    event: str = ""


class ASR:
    def __init__(self, num_threads: int | None = None):
        if not ASR_MODEL_FILE.exists():
            raise FileNotFoundError(
                f"ASR model missing: {ASR_MODEL_FILE}\nRun ./scripts/setup.sh first"
            )
        if not VAD_FILE.exists():
            raise FileNotFoundError(
                f"VAD model missing: {VAD_FILE}\nRun ./scripts/setup.sh first"
            )

        threads = num_threads or max(1, (os.cpu_count() or 4) // 2)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(ASR_MODEL_FILE),
            tokens=str(TOKENS_FILE),
            num_threads=threads,
            use_itn=True,
            language="auto",
            debug=False,
        )

        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = str(VAD_FILE)
        vad_config.silero_vad.threshold = 0.5
        vad_config.silero_vad.min_silence_duration = 0.25
        vad_config.silero_vad.min_speech_duration = 0.25
        vad_config.silero_vad.max_speech_duration = MAX_SEGMENT_SECONDS
        vad_config.sample_rate = SAMPLE_RATE
        self._vad_config = vad_config

        # sherpa-onnx recognizer is not documented as thread-safe; serialize.
        self._lock = threading.Lock()

    def _new_vad(self) -> sherpa_onnx.VoiceActivityDetector:
        return sherpa_onnx.VoiceActivityDetector(
            self._vad_config, buffer_size_in_seconds=100
        )

    def transcribe(
        self,
        samples: np.ndarray,
        language: str = "auto",
    ) -> list[Segment]:
        """samples: float32 mono 16k in [-1, 1]."""
        if samples.ndim != 1:
            samples = samples.reshape(-1)
        samples = samples.astype(np.float32, copy=False)

        # Short clip: skip VAD and recognize as one shot.
        if len(samples) <= int(MAX_SEGMENT_SECONDS * SAMPLE_RATE):
            seg = self._recognize_chunk(samples, 0.0, language)
            return [seg] if seg.text else []

        vad = self._new_vad()
        out: list[Segment] = []
        window = 512  # silero v4 expects 512-sample windows at 16k
        for i in range(0, len(samples), window):
            vad.accept_waveform(samples[i : i + window])
        vad.flush()

        while not vad.empty():
            speech = vad.front
            start = speech.start / SAMPLE_RATE
            chunk = np.asarray(speech.samples, dtype=np.float32)
            seg = self._recognize_chunk(chunk, start, language)
            if seg.text:
                out.append(seg)
            vad.pop()
        return out

    def _recognize_chunk(
        self, chunk: np.ndarray, offset: float, language: str
    ) -> Segment:
        # sherpa-onnx configures SenseVoice's language at recognizer-level,
        # so we keep it as "auto" and let the model detect; the `language`
        # argument here is kept only for upstream compatibility/logging.
        del language
        with self._lock:
            s = self._recognizer.create_stream()
            s.accept_waveform(SAMPLE_RATE, chunk)
            self._recognizer.decode_stream(s)
            r = s.result
        text = (r.text or "").strip()
        return Segment(
            start=offset,
            end=offset + len(chunk) / SAMPLE_RATE,
            text=text,
            language=getattr(r, "lang", "") or "",
            emotion=getattr(r, "emotion", "") or "",
            event=getattr(r, "event", "") or "",
        )


def decode_audio(path: str) -> np.ndarray:
    """Use ffmpeg to decode any input to mono float32 16kHz PCM."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.decode(errors='ignore')}")
    return np.frombuffer(proc.stdout, dtype=np.float32)
