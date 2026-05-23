# mac-self-host

Recipes for self-hosting AI inference services on Apple Silicon Macs. Each subdirectory is independent and ships its own README with full setup, run, and ops instructions.

| Directory | Service | Backend | Default port |
|---|---|---|---|
| [`qwen3-asr/`](./qwen3-asr/) | Qwen3-ASR (speech-to-text) | `mlx-qwen3-asr` (MLX) | `8000` |
| [`sense-voice/`](./sense-voice/) | SenseVoice-Small (speech-to-text, zh/en/ja/ko/yue) | `sherpa-onnx` (ONNX) | `8000` |
| [`qwen3.5-mlx/`](./qwen3.5-mlx/) | Qwen3.5 chat / text polish | `mlx-lm` (MLX) | `8301` |

All three expose **OpenAI-compatible HTTP APIs**, so any OpenAI client SDK (`openai`, `langchain`, etc.) can point at them by overriding `base_url`.

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4 series)
- macOS 13+
- `brew` for installation

Per-service Python / model / memory requirements live in each subdirectory's README.

## Typical combinations

- **Local voice input**: `sense-voice` or `qwen3-asr` for transcription → `qwen3.5-mlx` for punctuation, number normalization, and homophone fixes.
- **Local chat backend**: `qwen3.5-mlx` alone, used by any OpenAI-compatible client.
- **Offline transcription pipeline**: `sense-voice` for batch decoding of audio files into `srt` / `vtt` / `verbose_json`.

## License

No license file is included; treat as personal deployment notes unless stated otherwise per subdirectory.
