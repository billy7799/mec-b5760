#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OLD_DIR="${1:-$HOME/nfs/myir_xvf3800_stt}"
if [[ ! -x "$OLD_DIR/.venv/bin/python" ]]; then
    echo '기존 .venv가 없습니다. 새 설치는 bash install.sh를 사용하세요.' >&2
    exit 1
fi
OLD_VENV="$(cd -- "$OLD_DIR/.venv" && pwd -P)"
"$OLD_VENV/bin/python" -c 'import tkinter, numpy, webrtcvad, usb.core; from rknnlite.api import RKNNLite'
if [[ -e "$APP_DIR/.venv" || -L "$APP_DIR/.venv" ]]; then
    if [[ "$(realpath -- "$APP_DIR/.venv")" != "$OLD_VENV" ]]; then
        echo '이 앱의 .venv가 이미 있어 기존 환경 링크를 만들 수 없습니다.' >&2
        exit 1
    fi
else
    ln -s -- "$OLD_VENV" "$APP_DIR/.venv"
fi
bash "$APP_DIR/install_launcher.sh"
