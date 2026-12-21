#!/usr/bin/env bash
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
PY=${APP_PYTHON:-"$APP_DIR/.venv/bin/python"}
if [[ ! -x "$PY" ]]; then echo '[ERROR] bash install.sh SDK경로 를 먼저 실행하세요.' >&2; exit 1; fi
if [[ -n "${DX_SUITE:-}" ]]; then SDK_DIR=$DX_SUITE
elif [[ -f "$APP_DIR/sdk_path.txt" ]]; then IFS= read -r SDK_DIR < "$APP_DIR/sdk_path.txt"
else SDK_DIR=/home/myir/nfs/dx-all-suite; fi
# Do not cd into a Qt-enabled OpenCV wheel's plugin directory; Tk uses ImageTk.
export PYTHONUNBUFFERED=1
exec "$PY" "$APP_DIR/app.py" --sdk "$SDK_DIR" "$@"
