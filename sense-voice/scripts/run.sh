#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
exec uvicorn app.server:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" "$@"
