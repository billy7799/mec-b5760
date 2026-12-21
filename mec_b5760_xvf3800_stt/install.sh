#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $(id -u) -eq 0 ]]; then
    echo '일반 사용자 myir로 실행하세요: bash install.sh [RKNNLite2 wheel 경로]' >&2
    exit 1
fi
if [[ $# -gt 1 ]]; then echo 'Usage: bash install.sh [RKNNLite2-aarch64-cp310.whl]' >&2; exit 1; fi
if [[ $# -eq 1 && ! -f $1 ]]; then echo "Wheel not found: $1" >&2; exit 1; fi
sudo apt-get update
sudo apt-get install -y alsa-utils ffmpeg usbutils python3-tk python3-venv python3-pip curl libusb-1.0-0 libsndfile1 fonts-noto-cjk
python3 -m venv --system-site-packages "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -m pip install 'numpy>=1.24,<2' 'kaldi-native-fbank' 'onnxruntime' 'sentencepiece' 'soundfile' 'PyYAML' 'pyusb' 'webrtcvad-wheels'
if [[ $# -eq 1 ]]; then
    "$APP_DIR/.venv/bin/python" -m pip install "$1"
fi
# Board-vendor librknnrt and kernel drivers are deliberately preserved.
if ! "$APP_DIR/.venv/bin/python" -c 'from rknnlite.api import RKNNLite; print("RKNNLite import OK")'; then
    echo 'RKNNLite 미설치: 보드 런타임 버전에 맞는 aarch64 cp310 wheel을 받아 아래처럼 실행하세요.' >&2
    echo 'bash install.sh /path/to/rknn_toolkit_lite2-...-cp310-...aarch64.whl' >&2
    exit 2
fi
sudo tee /etc/udev/rules.d/70-myir-xvf3800.rules >/dev/null <<'RULE'
SUBSYSTEM=="usb", ATTR{idVendor}=="2886", ATTR{idProduct}=="001a", MODE="0660", GROUP="audio", TAG+="uaccess"
RULE
for group in audio video render; do
    if getent group "$group" >/dev/null; then sudo usermod -aG "$group" "$(id -un)"; fi
done
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=2886 --attr-match=idProduct=001a
chmod +x "$APP_DIR/run.sh" "$APP_DIR/install_launcher.sh" "$APP_DIR/diagnose.sh"
bash "$APP_DIR/install_launcher.sh"
echo '[OK] 패키지 설치 완료. 그룹 권한 적용을 위해 로그아웃/로그인 후 XVF3800 USB를 다시 연결하세요.'
echo '[NEXT] RK3576용 모델을 준비한 뒤: bash run.sh --model-dir ~/nfs/SenseVoiceSmall-RK3576'
