#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-$HOME/.local/python311/bin/python3}"
if [[ ! -x "$PY" ]]; then
    PY="$(command -v python3.11 || true)"
fi
if [[ -z "$PY" ]]; then
    echo "Python 3.11 not found; set PYTHON_BIN or install python3.11" >&2
    exit 1
fi
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip -i "$PIP_INDEX"
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
.venv/bin/pip install -r requirements.txt -i "$PIP_INDEX"

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "ffmpeg/ffprobe missing: install via EPEL/RPMFusion or a static binary, then rerun" >&2
    exit 1
fi
echo "setup complete: $(.venv/bin/python --version)"
