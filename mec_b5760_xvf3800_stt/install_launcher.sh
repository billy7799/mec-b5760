#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $(id -u) -eq 0 ]]; then echo 'sudo 없이 실행하세요.' >&2; exit 1; fi
chmod +x "$APP_DIR/run.sh"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
DESKTOP_DIR="${DESKTOP_DIR:-$HOME/Desktop}"
python3 - "$APP_DIR" "$DESKTOP_DIR" <<'PY'
import os,sys
from pathlib import Path
app=Path(sys.argv[1]); desktop=Path(sys.argv[2])
apps=Path(os.environ.get('XDG_DATA_HOME',str(Path.home()/'.local/share')))/'applications'
def desktop_value(s):
    return str(s).replace('\\','\\\\').replace('\n','\\n').replace('\r','\\r')
def exec_quote(s):
    s=str(s).replace('%','%%')
    for c in ['\\','"','`','$']: s=s.replace(c,'\\'+c)
    return desktop_value('"'+s+'"')
content='\n'.join(['[Desktop Entry]','Version=1.0','Type=Application',
 'Name=MEC-B5760 XVF3800 STT 비교','Comment=Whisper and SenseVoice STT, DOA, recording and playback',
 'Exec='+exec_quote(app/'run.sh'),'Path='+desktop_value(app),
 'Icon=audio-input-microphone','Terminal=false','StartupNotify=true','Categories=AudioVideo;Audio;Utility;',''])
for directory in [apps,desktop]:
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'mec-b5760-xvf3800-stt.desktop'
    path.write_text(content,encoding='utf-8'); path.chmod(0o755)
    print('[OK]',path)
PY
if command -v gio >/dev/null 2>&1; then gio set "$DESKTOP_DIR/mec-b5760-xvf3800-stt.desktop" metadata::trusted true 2>/dev/null || true; fi
