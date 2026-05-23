# asr-on-mac

OpenAI-compatible local ASR service running on Mac.
Backend: `sherpa-onnx` + SenseVoice-Small (Chinese / English / Japanese / Korean / Cantonese).

## Quick start

```bash
./scripts/setup.sh        # one-time: create venv, install deps, download models
./scripts/run.sh          # start server, defaults to http://127.0.0.1:8000
```

## Usage (works with the OpenAI SDK directly)

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-anything" \
  -F file=@audio.mp3 \
  -F model=sense-voice-small \
  -F response_format=verbose_json \
  -F language=auto
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-anything")
print(c.audio.transcriptions.create(
    model="sense-voice-small",
    file=open("audio.mp3", "rb"),
    response_format="text",
).text)
```

## Supported parameters

| Parameter | Description |
|------|------|
| `file` | Any audio that ffmpeg can decode |
| `model` | Any string; accepted for compatibility only |
| `language` | `auto` / `zh` / `en` / `ja` / `ko` / `yue`, default `auto` |
| `response_format` | `json` / `text` / `srt` / `vtt` / `verbose_json` |
| `prompt`, `temperature` | Accepted for compatibility, ignored |

## Requirements
- Python 3.10+
- `ffmpeg` (`brew install ffmpeg`)
