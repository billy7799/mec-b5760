#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${XVF_PYTHON:-$APP_DIR/.venv/bin/python}"
WORK_DIR="${XVF_WORK_DIR:-$APP_DIR/data}"
MODEL_DIR="${XVF_MODEL_DIR:-$HOME/nfs/SenseVoiceSmall-RK3576}"
mkdir -p "$WORK_DIR/logs"
if [[ ! -x $PYTHON_BIN ]]; then echo '먼저 bash install.sh 를 실행하세요.' >&2; exit 1; fi
cd "$APP_DIR"
LOG_FILE="$WORK_DIR/logs/launch_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" -u "$APP_DIR/app.py" --work-dir "$WORK_DIR" --model-dir "$MODEL_DIR" "$@" >> "$LOG_FILE" 2>&1
