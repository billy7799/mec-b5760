#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
# Set HELMET_PYTHON to the Python used by an existing working DX-M1 demo.
if [[ -n "${HELMET_PYTHON:-}" ]]; then
    PYTHON="$HELMET_PYTHON"
    if ! "$PYTHON" -c 'import dx_engine,cv2,numpy' >/dev/null 2>&1; then
        echo 'HELMET_PYTHON cannot import dx_engine/cv2/numpy.' >&2
        exit 1
    fi
else
    PYTHON=''
    candidates=(
        "$APP_DIR/.venv/bin/python"
        "$HOME/nfs/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python"
        "$HOME/nfs/dx-all-suite/dx-runtime/dx_stream/venv-dx_stream/bin/python"
        "$HOME/nfs/myir_dxm1_camera/.venv/bin/python"
        "python3"
    )
    for candidate in "${candidates[@]}"; do
        if "$candidate" -c 'import dx_engine,cv2,numpy' >/dev/null 2>&1; then
            PYTHON="$candidate"
            break
        fi
    done
    if [[ -z "$PYTHON" ]]; then
        echo 'No Python environment with dx_engine, cv2 and numpy found.' >&2
        echo 'Use: HELMET_PYTHON=/path/to/working/dxrt/python bash run_helmet_dual_ipcam.sh' >&2
        echo 'If using Ubuntu python3-opencv: create a venv with --system-site-packages.' >&2
        exit 1
    fi
fi
export OPENCV_LOG_LEVEL=SILENT
export AV_LOG_FORCE_NOCOLOR=1
echo "Python: $PYTHON"
exec "$PYTHON" -u "$APP_DIR/helmet_dual_ipcam.py" "$@"
