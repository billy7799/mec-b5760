#!/usr/bin/env bash
# Install a per-user menu entry and desktop shortcut for myir_dxm1_camera/run.sh.
# Usage: bash install_myir_dxm1_camera_launcher.sh [APP_DIRECTORY]
set -euo pipefail

if [[ $(id -u) -eq 0 && -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
    echo '[ERROR] sudo 없이 GUI 로그인 사용자로 실행하세요.' >&2
    exit 1
fi
command -v python3 >/dev/null || { echo '[ERROR] python3가 필요합니다.' >&2; exit 1; }
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -gt 1 ]]; then
    echo "사용법: bash $0 [앱 폴더]" >&2; exit 1
elif [[ $# -eq 1 ]]; then
    APP_DIR=$1
elif [[ -f "$SCRIPT_DIR/run.sh" && -f "$SCRIPT_DIR/app.py" ]]; then
    APP_DIR=$SCRIPT_DIR
else
    APP_DIR="$HOME/nfs/myir_dxm1_camera"
fi
if [[ ! -f "$APP_DIR/run.sh" || ! -f "$APP_DIR/app.py" ]]; then
    echo "[ERROR] run.sh/app.py 없음: $APP_DIR" >&2
    echo "bash $0 /home/myir/nfs/myir_dxm1_camera" >&2
    exit 1
fi
APP_DIR=$(cd -- "$APP_DIR" && pwd)
chmod u+x "$APP_DIR/run.sh"
APPLICATIONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_DIR=''
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR=$(xdg-user-dir DESKTOP 2>/dev/null || true)
fi
if [[ -z "$DESKTOP_DIR" ]]; then DESKTOP_DIR="$HOME/Desktop"; fi
mkdir -p -- "$APPLICATIONS_DIR"
MENU_FILE="$APPLICATIONS_DIR/myir-dxm1-camera.desktop"

python3 - "$APP_DIR" "$MENU_FILE" <<'PY'
import pathlib
import sys
app = pathlib.Path(sys.argv[1])
# Desktop Entry strings and Exec arguments use separate escape layers.
def value(s):
    return str(s).replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
def argument(s):
    s = str(s).replace('%', '%%')
    for c in ['\\', '"', '`', '$']:
        s = s.replace(c, '\\' + c)
    return '"' + s + '"'
content = '\n'.join([
    '[Desktop Entry]',
    'Version=1.0',
    'Type=Application',
    'Name=MYIR DX-M1 Camera',
    'Name[ko]=MYIR DX-M1 카메라',
    'Comment=USB camera object detection and face registration with DEEPX DX-M1',
    'Comment[ko]=DEEPX DX-M1 사람·사물 인식 및 얼굴 등록',
    'Exec=' + value('/bin/bash ' + argument(app / 'run.sh')),
    'Path=' + value(app),
    'Icon=camera-web',
    'Terminal=true',
    'StartupNotify=false',
    'Categories=AudioVideo;Video;',
    'Keywords=MYIR;DEEPX;DX-M1;Camera;Face;',
    '',
])
path = pathlib.Path(sys.argv[2])
path.write_text(content, encoding='utf-8')
path.chmod(0o755)
PY

if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$MENU_FILE"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPLICATIONS_DIR" >/dev/null 2>&1 || true
fi
printf '[OK] 메뉴 런처: %s\n' "$MENU_FILE"
# Some desktops disable desktop icons by pointing DESKTOP at the home directory.
if [[ "$DESKTOP_DIR" != "$HOME" && "$DESKTOP_DIR" != "$HOME/" ]]; then
    mkdir -p -- "$DESKTOP_DIR"
    DESKTOP_FILE="$DESKTOP_DIR/myir-dxm1-camera.desktop"
    cp -- "$MENU_FILE" "$DESKTOP_FILE"
    chmod u+x "$DESKTOP_FILE"
    if command -v gio >/dev/null 2>&1; then
        gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true
    fi
    printf '[OK] 바탕화면 바로가기: %s\n' "$DESKTOP_FILE"
    echo '[INFO] 첫 실행 시 필요하면 우클릭 → 실행 허용(Allow Launching)을 선택하세요.'
fi
printf '[OK] 실행 대상: %s/run.sh\n' "$APP_DIR"
echo '[INFO] 메뉴에서 MYIR DX-M1 Camera를 실행한 후 GUI의 시작 버튼을 누르세요.'
echo '[INFO] 실행 로그 확인용 터미널과 카메라 창이 함께 열립니다.'
