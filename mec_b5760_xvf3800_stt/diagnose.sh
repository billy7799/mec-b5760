#!/usr/bin/env bash
set -uo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${XVF_WORK_DIR:-$APP_DIR/data}"
mkdir -p "$WORK_DIR/logs"
REPORT="$WORK_DIR/logs/diagnose_$(date +%Y%m%d_%H%M%S).log"
{
    date -Is
    uname -a
    cat /etc/os-release
    id
    arecord -l
    aplay -l
    arecord -L
    aplay -L
    lsusb
    ls -l /dev/dri /dev/snd
    ldconfig -p | rg 'rknn|usb-1.0|sndfile' || ldconfig -p | grep -E 'rknn|usb-1.0|sndfile'
    cat /sys/kernel/debug/rknpu/version 2>/dev/null || true
    if command -v lspci >/dev/null; then lspci -nn; fi
    if command -v dxrt-cli >/dev/null; then dxrt-cli -s; fi
    "${XVF_PYTHON:-$APP_DIR/.venv/bin/python}" - <<'PY'
import importlib, platform
from importlib.metadata import version
print('Python:',platform.python_version(), 'machine:',platform.machine())
for module in ['numpy','rknnlite.api','webrtcvad','usb.core','kaldi_native_fbank','onnxruntime','sentencepiece','soundfile','yaml','tkinter']:
    try: importlib.import_module(module); print(module,'OK')
    except Exception as e: print(module,repr(e))
for package in ['rknn-toolkit-lite2','numpy','onnxruntime']:
    try: print(package,version(package))
    except Exception: pass
PY
} > "$REPORT" 2>&1
cat "$REPORT"
echo "[SAVED] $REPORT"
