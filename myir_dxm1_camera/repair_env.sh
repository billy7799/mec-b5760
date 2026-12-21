#!/usr/bin/env bash
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
PY="$APP_DIR/.venv/bin/python"
if [[ ! -x "$PY" ]]; then echo '[ERROR] 먼저 bash install.sh /SDK경로 를 실행하세요.' >&2; exit 1; fi
# --ignore-installed ensures no package is removed from a referenced SDK/system environment.
"$PY" -m pip install --ignore-installed --only-binary=:all: --no-deps -r "$APP_DIR/requirements-camera.txt"
"$PY" - <<'PY'
import sys
from pathlib import Path
import numpy, cv2, PIL, tkinter, dx_engine
from PIL import ImageTk
root=Path(sys.prefix).resolve()
for m in [numpy,cv2,PIL]:
    path=Path(m.__file__).resolve()
    if root not in path.parents:
        raise RuntimeError(f'{m.__name__}가 앱 밖에서 로드됨: {path}')
    print(f'[OK] {m.__name__} {m.__version__}: {path}')
assert numpy.__version__=='1.26.4'
assert cv2.__version__=='4.8.1'
assert PIL.__version__=='10.4.0'
print('[OK] DX-RT:',dx_engine.__file__)
print('[OK] Tk / ImageTk import')
PY
SDK_DIR=${1:-${DX_SUITE:-/home/myir/nfs/dx-all-suite}}
if [[ -d "$SDK_DIR/dx-runtime/dx_app/src/python_example/common" ]]; then
  printf '%s\n' "$(realpath "$SDK_DIR")" > "$APP_DIR/sdk_path.txt"
fi
echo '[OK] 앱 Python 환경 점검 완료. bash run.sh --check'
