# Qwen3-ASR self-hosted on Mac (MLX)

Run Qwen3-ASR on Apple Silicon Macs via [`mlx-qwen3-asr`](https://github.com/moona3k/mlx-qwen3-asr) (a community MLX port), exposed through an OpenAI-compatible HTTP server.

> ⚠️ The official `qwen-asr-serve` / vLLM backend is CUDA-only and does not run on Mac. MLX is the only viable local path.

## Model selection

| Model | Weights (fp16) | Latency (M3 Max, 6s Chinese clip) | Use case |
|---|---|---|---|
| `Qwen/Qwen3-ASR-0.6B` ⭐ **recommended for local** | ~1.2 GB | **~400 ms (14× realtime)** | Clean short Chinese/English clips, everyday local use |
| `Qwen/Qwen3-ASR-1.7B` | ~3.4 GB | ~1100 ms (5× realtime) | Harder cases (noise / accent / jargon), accuracy-focused |

For short clean clips the 0.6B is already close to 1.7B quality, so the commands below default to 0.6B. Switch to 1.7B by changing `--model`.

## Requirements

| Item | Value |
|---|---|
| Chip | Apple Silicon (M1/M2/M3/M4 series) |
| Memory | ≥4 GB free for 0.6B / ≥8 GB free for 1.7B |
| OS | macOS (13+ recommended) |
| Python | 3.10–3.13 (**3.14 not supported**) |
| Tools | `brew`, `uv` |

Reference environment: Apple Silicon M3 Max, recent macOS, Python 3.13.

## Installation

### 1) Install uv (venv + package manager)

```bash
brew install uv
```

### 2) Create project directory and venv

```bash
mkdir -p ~/App/qwen-asr && cd ~/App/qwen-asr
uv venv --python 3.13
```

### 3) Install mlx-qwen3-asr with server extras

```bash
uv pip install "mlx-qwen3-asr[serve]"
```

This pulls in `mlx + mlx-metal + numpy + fastapi + uvicorn + huggingface-hub`, etc.

## Required local patches

`mlx-qwen3-asr` 0.3.5 has two issues in server mode that need patching directly inside the venv.

> Files live under: `~/App/qwen-asr/.venv/lib/python3.13/site-packages/mlx_qwen3_asr/`

### Patch 1: fix MLX cross-thread error

The server dispatches inference to a worker thread via `asyncio.to_thread`, which makes MLX raise:

```
There is no Stream(gpu, 1) in current thread.
```

Run inference on the main thread instead (the server already holds `inference_lock` for serialization, so no concurrency is lost).

Edit `session.py`, around line 173, change:

```python
return await asyncio.to_thread(
    self.transcribe,
    audio,
    draft_model=draft_model,
    **_transcribe_options_to_kwargs(options, include_dtype=False),
)
```

to:

```python
return self.transcribe(
    audio,
    draft_model=draft_model,
    **_transcribe_options_to_kwargs(options, include_dtype=False),
)
```

### Patch 2: make `--api-key` truly optional

Startup fails when `--api-key` is omitted. Two edits make auth disabled when no key is set.

Edit `server.py`:

**A.** At the top of `_check_auth` (around line 161), add an early return:

```python
def _check_auth(request: Request) -> str:
    """Validate Bearer token and return the API key."""
    if not state.api_keys_set:
        return ""
    auth = request.headers.get("authorization", "")
    ...
```

**B.** Remove the mandatory check (around line 760):

```python
# Before:
if not config.api_keys:
    errors.append("at least one API key is required (--api-key or MLX_ASR_API_KEY)")

# After:
# api_keys optional: when empty, auth is disabled
```

## Running the server

### First launch (downloads model from the network)

Do **not** set `HF_HUB_OFFLINE` — let it fetch weights from HuggingFace:

```bash
cd ~/App/qwen-asr
nohup .venv/bin/mlx-qwen3-asr serve \
  --model Qwen/Qwen3-ASR-0.6B \
  --host 127.0.0.1 --port 8000 \
  > server.log 2>&1 &
echo $! > server.pid
```

0.6B is ~1.2 GB to download; 1.7B is ~3.4 GB. The server starts automatically once the download completes.

### Subsequent launches (cache warm, offline fast-start)

```bash
cd ~/App/qwen-asr
HF_HUB_OFFLINE=1 nohup .venv/bin/mlx-qwen3-asr serve \
  --model Qwen/Qwen3-ASR-0.6B \
  --host 127.0.0.1 --port 8000 \
  > server.log 2>&1 &
echo $! > server.pid
```

**Notes:**
- `HF_HUB_OFFLINE=1` skips HuggingFace network checks. **Drop it on the first launch** so the model can download; add it later to avoid hanging on SSL handshakes when the network is flaky.
- `--host 127.0.0.1` binds to localhost only. To expose externally, use `0.0.0.0` and **always** set `--api-key`.
- Weights are cached under `~/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-0.6B/` (or the 1.7B equivalent).

Warm start takes ~10 seconds. The server is ready when you see:

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

## Calling the API

OpenAI-compatible `audio/transcriptions` endpoint:

### curl

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@your.wav" \
  -F "model=Qwen/Qwen3-ASR-0.6B"
```

Response:

```json
{"text": "recognized transcript"}
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

with open("your.wav", "rb") as f:
    resp = client.audio.transcriptions.create(
        model="Qwen/Qwen3-ASR-0.6B",
        file=f,
    )
print(resp.text)
```

### Enabling auth (mandatory when exposed publicly)

Pass `--api-key` at startup and send `Authorization: Bearer <key>` from the client.

```bash
HF_HUB_OFFLINE=1 .venv/bin/mlx-qwen3-asr serve \
  --model Qwen/Qwen3-ASR-0.6B \
  --host 0.0.0.0 --port 8000 \
  --api-key "$(openssl rand -hex 16)"
```

## Performance reference (M3 Max, 48 GB)

20–30 character Chinese short clips (5–7s audio), median of 10 runs:

| Configuration | Median latency | RTFx | Short-clip accuracy |
|---|---|---|---|
| **Local 0.6B** (recommended) | **~424 ms** | **~14×** | 5/5 correct on TTS test |
| Local 1.7B | ~1133 ms | ~5× | 5/5 correct |
| Reference: remote NVIDIA Spark + vLLM 1.7B | ~706 ms | ~9× | 5/5 correct |

**Key takeaway: for clean short Chinese clips, local 0.6B is ~1.67× faster than the remote Spark 1.7B with no perceptible quality drop.**

0.6B accuracy degrades in cases such as (validate against your own data before production):

- Real recordings with background noise
- Strong dialect or accent
- Domain jargon, person/place names
- Long audio (30s+)
- Mixed Chinese/English sentences

If you see obvious errors, switch to 1.7B by changing `--model`.

## Operations

### Tail logs
```bash
tail -f ~/App/qwen-asr/server.log
```

### Stop
```bash
kill $(cat ~/App/qwen-asr/server.pid)
```

### Switch model (0.6B ↔ 1.7B)
Stop the old server and restart with a different `--model`. Weight caches are independent and do not conflict.

### After upgrading mlx-qwen3-asr

Upgrades overwrite the venv source files, so **both patches must be reapplied**.

```bash
cd ~/App/qwen-asr
uv pip install -U "mlx-qwen3-asr[serve]"
# Then re-apply the two patches above.
```

## Known limitations

- Apple Silicon only (no Intel Mac backend)
- Single-process serial inference (guarded by `inference_lock`); concurrent requests queue
- Community project (not official Qwen); weights are official but encoder/decoder are rewritten without formal semantic-equivalence verification
- Streaming mode is not enabled in this deployment
