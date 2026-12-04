#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v python3.11 >/dev/null 2>&1; then
    echo "python3.11 missing: install it (e.g. sudo dnf install -y python3.11 python3.11-pip)" >&2
    exit 1
fi
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
.venv/bin/pip install -r requirements.txt
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "ffmpeg/ffprobe missing: install via EPEL/RPMFusion or a static binary, then rerun" >&2
    exit 1
fi
echo "setup complete: $(.venv/bin/python --version)"
