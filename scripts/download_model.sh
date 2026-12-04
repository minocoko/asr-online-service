#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != "--yes" ]]; then
    echo "refusing to download ~900MB model without explicit --yes" >&2
    exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DEST="$ROOT/models/SenseVoiceSmall"
mkdir -p "$DEST"
"$ROOT/.venv/bin/python" - <<'PY'
from modelscope import snapshot_download
snapshot_download('iic/SenseVoiceSmall', local_dir='models/SenseVoiceSmall')
PY
