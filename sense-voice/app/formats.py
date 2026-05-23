"""Output formatters compatible with OpenAI audio transcription responses."""
from __future__ import annotations

from .asr import Segment


def _ts_srt(t: float) -> str:
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(t: float) -> str:
    return _ts_srt(t).replace(",", ".")


def to_text(segs: list[Segment]) -> str:
    return " ".join(s.text for s in segs if s.text).strip()


def to_srt(segs: list[Segment]) -> str:
    lines = []
    for i, s in enumerate(segs, 1):
        lines.append(str(i))
        lines.append(f"{_ts_srt(s.start)} --> {_ts_srt(s.end)}")
        lines.append(s.text)
        lines.append("")
    return "\n".join(lines)


def to_vtt(segs: list[Segment]) -> str:
    lines = ["WEBVTT", ""]
    for s in segs:
        lines.append(f"{_ts_vtt(s.start)} --> {_ts_vtt(s.end)}")
        lines.append(s.text)
        lines.append("")
    return "\n".join(lines)


def to_verbose_json(segs: list[Segment], language: str) -> dict:
    return {
        "task": "transcribe",
        "language": language,
        "duration": segs[-1].end if segs else 0.0,
        "text": to_text(segs),
        "segments": [
            {
                "id": i,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text,
                "language": s.language,
                "emotion": s.emotion,
                "event": s.event,
            }
            for i, s in enumerate(segs)
        ],
    }
