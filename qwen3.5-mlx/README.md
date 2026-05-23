# Qwen3.5 on Mac via mlx-lm

Run Qwen3.5 (or any MLX-format chat model) on Apple Silicon as a long-running, OpenAI-compatible HTTP service. Built on [`mlx-lm`](https://github.com/ml-explore/mlx-lm) and managed by `launchd` for auto-start + auto-restart.

This is the **LLM polish** half of a typical local voice-input stack: ASR feeds raw text in, this server cleans punctuation, normalizes numbers, and fixes homophones. It works equally well as a general-purpose local chat backend for any OpenAI-compatible client.

> The default model below is `mlx-community/Qwen3.5-4B-MLX-4bit` (~2.5 GB). Swap the `--model` argument for any other MLX-community model.

## Requirements

| Item | Value |
|---|---|
| Chip | Apple Silicon (M1/M2/M3/M4 series) |
| Memory | ≥8 GB free for a 4B 4-bit model |
| OS | macOS 13+ |
| Tools | `brew`, plus `hf` CLI from `huggingface_hub` for predownload |

`mlx-lm` is shipped as a Homebrew formula and bundles its own Python runtime, so no system Python work is needed.

## Install

### 1) Install mlx-lm

```bash
brew install mlx-lm
```

This installs the `mlx_lm.server` binary at `/opt/homebrew/opt/mlx-lm/bin/mlx_lm.server` and registers a default LaunchAgent (`homebrew.mxcl.mlx-lm`) that listens on `127.0.0.1:8080` with **lazy** model loading.

We replace that LaunchAgent below to:
- bind a different port (`8301`),
- **eager-load** a specific model at startup (no first-request stall),
- run fully offline once the weights are cached.

### 2) Install the `hf` CLI (for model downloads)

```bash
pip install -U "huggingface_hub[cli]"
hf --version
```

### 3) Predownload the model

```bash
hf download mlx-community/Qwen3.5-4B-MLX-4bit
```

Weights land in `~/.cache/huggingface/hub/`. About 2.5 GB for the 4-bit 4B model.

> If your network can't reach huggingface.co reliably, set a mirror first: `export HF_ENDPOINT=https://hf-mirror.com`.

## Run as a launchd service

The pre-baked Homebrew LaunchAgent loads models lazily — every first request to a new model triggers a 5–8 s stall while weights load onto the GPU. To pin a model at startup, install a custom LaunchAgent.

### 1) Stop the default Homebrew agent (if it was started)

```bash
brew services stop mlx-lm 2>/dev/null || true
```

### 2) Write the custom LaunchAgent

Save the following to `~/Library/LaunchAgents/local.mlx-lm.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>local.mlx-lm</string>

    <key>ProgramArguments</key>
    <array>
        <string>/opt/homebrew/opt/mlx-lm/bin/mlx_lm.server</string>
        <string>--port</string>
        <string>8301</string>
        <string>--model</string>
        <string>mlx-community/Qwen3.5-4B-MLX-4bit</string>
    </array>

    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>

    <key>EnvironmentVariables</key>
    <dict>
        <key>HF_HUB_OFFLINE</key>
        <string>1</string>
        <key>TRANSFORMERS_OFFLINE</key>
        <string>1</string>
    </dict>

    <key>WorkingDirectory</key>
    <string>/opt/homebrew/var</string>
    <key>StandardOutPath</key>
    <string>/opt/homebrew/var/log/mlx-lm.log</string>
    <key>StandardErrorPath</key>
    <string>/opt/homebrew/var/log/mlx-lm.log</string>
</dict>
</plist>
```

Notes on each block:
- `--model` is passed eagerly so the weights load into GPU memory at boot. The first HTTP request after a fresh launch is already warm (≈0.3–0.9 s end-to-end).
- `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` skip all huggingface.co reachability checks. Drop these env vars on the very first launch if the model has never been downloaded. Once weights are cached, keeping them avoids hangs when the network is flaky.
- `KeepAlive=true` makes launchd respawn the process on crash.
- `RunAtLoad=true` starts the process at login and after `launchctl load`.

### 3) Load it

```bash
launchctl unload ~/Library/LaunchAgents/local.mlx-lm.plist 2>/dev/null || true
launchctl load   ~/Library/LaunchAgents/local.mlx-lm.plist
```

Check that it bound the port:

```bash
lsof -nP -iTCP:8301 -sTCP:LISTEN
```

Expected: a single `Python` process serving `mlx_lm.server`.

## Verify

```bash
curl -s http://127.0.0.1:8301/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "messages": [{"role":"user","content":"Hello"}],
    "max_tokens": 30,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | jq -r '.choices[0].message.content'
```

First request after launch: ≈0.3–0.9 s. Subsequent identical-prefix requests: even faster (prompt cache hit).

## Critical: disable Qwen3.5 thinking mode

The Qwen3.5 series ships with a hybrid reasoning mode that emits hundreds of `<think>` tokens before the actual answer — 5–10× slower than necessary for short formatting / rewriting tasks. **Always** pass:

```json
"chat_template_kwargs": { "enable_thinking": false }
```

This is per-request, not a server flag. Wire it into every client you point at this service.

## Service operations

```bash
# Start / stop
launchctl load   ~/Library/LaunchAgents/local.mlx-lm.plist
launchctl unload ~/Library/LaunchAgents/local.mlx-lm.plist

# Restart (e.g. after editing the plist)
launchctl unload ~/Library/LaunchAgents/local.mlx-lm.plist
launchctl load   ~/Library/LaunchAgents/local.mlx-lm.plist

# Status
launchctl list | grep mlx-lm

# Tail logs
tail -f /opt/homebrew/var/log/mlx-lm.log

# Inspect what is actually listening
lsof -nP -iTCP:8301 -sTCP:LISTEN
```

## Switching models

Edit the `--model` value in the plist (and `ProgramArguments` order if needed), then unload + load. Examples of MLX-community models that are drop-in compatible:

| Model | Approx. size | Notes |
|---|---|---|
| `mlx-community/Qwen3.5-4B-MLX-4bit` | ~2.5 GB | Default; good quality/latency balance |
| `mlx-community/Qwen3.5-1.5B-MLX-4bit` | ~1 GB | Smaller / faster, weaker on long context |
| `mlx-community/Qwen3.5-9B-MLX-4bit` | ~5.5 GB | Stronger; ≈2× slower than 4B |

Predownload any new model with `hf download <id>` before pointing the service at it (or temporarily drop the `HF_HUB_OFFLINE` env vars on first launch).

## Exposing on the LAN (optional)

`mlx_lm.server` has no built-in auth and binds to `127.0.0.1` by default. To expose it on the LAN you would need to add `--host 0.0.0.0` to `ProgramArguments` and front it with something that enforces auth — Caddy / nginx + a static bearer token works well. **Do not** put a bare `mlx_lm.server` on a routable interface.

## Performance reference

M-series Apple Silicon, `mlx-lm` 0.31.3, `Qwen3.5-4B-MLX-4bit`:

| Stage | Typical latency |
|---|---|
| Single-shot warm request (≤200 in / ≤100 out tokens) | 0.3–0.9 s |
| First request after launch (already eager-loaded) | 0.3–0.9 s |
| Same request after prompt-cache warmup | <0.3 s |

Prompt cache hit rate is ~99 % when the system prompt is fixed across requests, which makes prefix recomputation essentially free.

## Why not LM Studio (or llama.cpp)

- `llama.cpp` silently disables KV-cache reuse for MoE models in some configurations ([lmstudio bug #1563](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1563)).
- Even for dense models, LM Studio benchmarks 3–6× slower than `mlx_lm.server` at the same quantization on identical hardware.
- `mlx_lm.server` is a thin OpenAI-compatible shim over MLX — fewer moving parts, no GUI overhead.

## Known limitations

- Apple Silicon only (no Intel Mac backend).
- Single in-flight request; concurrent clients are queued.
- No native auth — must be fronted by a reverse proxy if exposed beyond `127.0.0.1`.
- Lazy model swap costs the full load time (~5–8 s for 4B). For multi-model serving, run multiple LaunchAgents on different ports rather than relying on lazy load.
