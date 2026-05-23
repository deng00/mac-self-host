#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required: brew install ffmpeg" >&2
  exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

mkdir -p models
cd models

ASR_DIR="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
if [ ! -d "$ASR_DIR" ]; then
  echo "Downloading SenseVoice-Small ONNX..."
  curl -L -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${ASR_DIR}.tar.bz2"
  tar xvf "${ASR_DIR}.tar.bz2"
  rm "${ASR_DIR}.tar.bz2"
fi

VAD_FILE="silero_vad.onnx"
if [ ! -f "$VAD_FILE" ]; then
  echo "Downloading Silero VAD..."
  curl -L -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${VAD_FILE}"
fi

echo
echo "Done. Start the server with: ./scripts/run.sh"
