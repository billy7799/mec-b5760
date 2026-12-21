#!/usr/bin/env bash
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
SDK_DIR=${1:-${DX_SUITE:-/home/myir/nfs/dx-all-suite}}
if [[ ! -d "$SDK_DIR/dx-runtime/dx_app/src/python_example/common" ]]; then
  echo "[ERROR] SDK 경로 확인: bash install.sh /실제/dx-all-suite" >&2; exit 1
fi
if [[ $(id -u) -eq 0 ]]; then SUDO=(); else SUDO=(sudo); fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y python3-venv python3-tk python3-numpy python3-pil python3-pil.imagetk python3-opencv v4l-utils fonts-noto-cjk unzip curl
# Reuse the existing DX runtime interpreter; never upgrade SDK packages or numpy.
BASE_PY=${DX_PYTHON:-}
if [[ -z "$BASE_PY" ]]; then
  for candidate in "$SDK_DIR/dx-runtime/venv-dx-runtime/bin/python" "$SDK_DIR/dx-runtime/dx_stream/venv-dx_stream/bin/python" /usr/bin/python3; do
    if "$candidate" -c 'import dx_engine' >/dev/null 2>&1; then BASE_PY=$candidate; break; fi
  done
fi
if [[ -z "$BASE_PY" ]] || ! "$BASE_PY" -c 'import dx_engine' >/dev/null 2>&1; then
  echo '[ERROR] 기존 DX-RT Python을 찾지 못했습니다. DX_PYTHON=/경로/bin/python bash install.sh SDK경로' >&2; exit 1
fi
# Create a separate app venv with access to the installed SDK site-packages.
"$BASE_PY" -m venv --system-site-packages "$APP_DIR/.venv"
SDK_SITE=$("$BASE_PY" -c 'import dx_engine; from pathlib import Path; print(Path(dx_engine.__file__).resolve().parent.parent)')
APP_SITE=$("$APP_DIR/.venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$SDK_SITE" > "$APP_SITE/myir_dx_runtime.pth"
bash "$APP_DIR/repair_env.sh" "$SDK_DIR"
printf '%s\n' "$(realpath "$SDK_DIR")" > "$APP_DIR/sdk_path.txt"
chmod +x "$APP_DIR/run.sh" "$APP_DIR/download_models.sh" "$APP_DIR/repair_env.sh"
if [[ -e /dev/dxrt0 ]]; then ls -l /dev/dxrt0; else echo '[WARN] /dev/dxrt0 없음: DX-M1 드라이버/PCIe 확인 필요'; fi
if [[ $(id -u) -ne 0 ]]; then
  if [[ " $(id -nG) " != *" video "* ]]; then
    "${SUDO[@]}" usermod -aG video "$(id -un)"
    echo '[INFO] video 그룹 적용을 위해 로그아웃/로그인하세요.'
  fi
fi
echo '[OK] 설치 완료. bash download_models.sh 후 bash run.sh'
echo '[INFO] GUI는 보드의 그래픽 데스크톱 터미널에서 실행하세요.'
