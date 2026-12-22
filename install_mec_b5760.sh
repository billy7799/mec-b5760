#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
STT_APP="$ROOT/mec_b5760_xvf3800_stt"
CAMERA_APP="$ROOT/myir_dxm1_camera"
HELMET_APP="$ROOT/helmet_demo/helmet_ipcam_dxm1"
NFS_DIR="$HOME/nfs"
DX_SUITE=${DX_SUITE:-"$NFS_DIR/dx-all-suite"}
DX_REPO="$DX_SUITE/dx-runtime"
DX_REVISION=73ff9904f52f2a1bd6ae14704320da09cbdd3cf2
ROCKCHIP_BASE=https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2
WHEEL_NAME=rknn_toolkit_lite2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/mec-b5760"
MODEL_ARGS=(--nfs-dir "$NFS_DIR")
FULL=0
MODE=install
HEADERS_DEB=''

fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'HELP'
Usage: bash install_mec_b5760.sh [options]
  --source-board USER@HOST   Copy approved Whisper and helmet models from ~/nfs via SSH
  --assets-dir DIR           Read those same models from a local copy of ~/nfs
  --full                     Require Whisper and helmet models already at their target paths
  --kernel-headers-deb FILE  Use this MYIR headers package if the DX driver needs a build
  --models-only              Prepare STT models and any selected helmet model, without sudo
  --verify-only              Check installed models and run RKNN and DX-M1 smoke tests
  -h, --help                 Show help

DX_SUITE optionally selects the SDK directory (default: ~/nfs/dx-all-suite).
--source-board and --assets-dir both enable the full set of demos.
HELP
}

while (($#)); do
    case "$1" in
        --source-board|--assets-dir)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "$1 requires an argument"
            MODEL_ARGS+=("$1" "$2"); FULL=1; shift 2 ;;
        --kernel-headers-deb)
            [[ $# -ge 2 && -f $2 && $2 == *.deb ]] || fail "Specify a MYIR kernel headers .deb"
            HEADERS_DEB=$(realpath -- "$2"); shift 2 ;;
        --full) FULL=1; shift ;;
        --models-only|--verify-only)
            [[ $MODE == install ]] || fail "Use only one mode"
            MODE=${1#--}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1" ;;
    esac
done
if ((FULL)); then MODEL_ARGS+=(--full); fi

prepare_models() { python3 "$ROOT/scripts/prepare_mec_models.py" "${MODEL_ARGS[@]}" "$@"; }

if [[ $MODE == models-only ]]; then
    prepare_models
    exit 0
fi

[[ $(id -u) != 0 ]] || fail "Run without sudo as the desktop user"
source /etc/os-release
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 22.04 && $(uname -m) == aarch64 ]] ||
    fail "MEC-B5760 Ubuntu 22.04 ARM64 is required"
[[ -r /proc/device-tree/compatible ]] &&
    tr '\0' '\n' < /proc/device-tree/compatible | grep -Fxq rockchip,rk3576 ||
    fail "RK3576 board was not detected"
python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))' ||
    fail "Ubuntu system Python 3.10 is required"

mkdir -p -- "$CACHE"
exec 9>"$CACHE/install.lock"
flock -n 9 || fail "Another MEC-B5760 installer is running"

verified_download() {
    local url=$1 destination=$2 sha=$3 temporary
    if [[ ! -f $destination ]]; then
        temporary=$(mktemp -- "${destination}.XXXXXX")
        if ! curl --fail --location --retry 3 --connect-timeout 20 --max-time 600 \
            --output "$temporary" "$url" ||
           ! printf '%s  %s\n' "$sha" "$temporary" | sha256sum --check --status; then
            rm -f -- "$temporary"
            fail "Download or SHA-256 check failed: $url"
        fi
        mv -- "$temporary" "$destination"
    fi
    printf '%s  %s\n' "$sha" "$destination" | sha256sum --check --status ||
        fail "SHA-256 check failed for cached file: $destination"
}

rknn_library() {
    # Keep the BSP library if the dynamic linker can load it.
    python3 -c 'import ctypes; ctypes.CDLL("librknnrt.so")' >/dev/null 2>&1
}

install_rknn() {
    if ! rknn_library; then
        for path in /usr/lib/librknnrt.so /usr/lib/aarch64-linux-gnu/librknnrt.so /usr/local/lib/librknnrt.so; do
            [[ ! -e $path ]] || fail "Existing RKNN BSP library could not load: $path"
        done
        verified_download "$ROCKCHIP_BASE/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" \
            "$CACHE/librknnrt.so" d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8
        sudo install -m 0644 "$CACHE/librknnrt.so" /usr/local/lib/librknnrt.so
        sudo ldconfig
        rknn_library || fail "Could not load librknnrt.so after installation"
    fi
    verified_download "$ROCKCHIP_BASE/rknn-toolkit-lite2/packages/$WHEEL_NAME" \
        "$CACHE/$WHEEL_NAME" 821e80c95e6838308c133915660b1a6ae78bb8d079b2cbbd46a02dae61192d33
    bash "$STT_APP/install.sh" "$CACHE/$WHEEL_NAME"
}

ensure_headers() {
    local kernel build
    kernel=$(uname -r)
    build="/lib/modules/$kernel/build"
    if [[ ! -r "$build/Makefile" || ! -r "$build/include/config/auto.conf" ]]; then
        if [[ -n $HEADERS_DEB ]]; then
            sudo apt-get install -y "$HEADERS_DEB"
        elif apt-cache show "linux-headers-$kernel" >/dev/null 2>&1; then
            sudo apt-get install -y "linux-headers-$kernel"
        fi
    fi
    [[ -r "$build/Makefile" && -r "$build/include/config/auto.conf" ]] ||
        fail "Headers for $kernel are missing. Supply the matching MYIR BSP .deb with --kernel-headers-deb."
    [[ -r "$build/include/config/kernel.release" && $(<"$build/include/config/kernel.release") == "$kernel" ]] ||
        fail "Kernel headers at $build do not match $kernel"
}

ensure_dx_checkout() {
    if [[ ! -f "$DX_REPO/install.sh" ]]; then
        mkdir -p -- "$DX_REPO"
        if [[ ! -e "$DX_REPO/.git" ]]; then
            [[ -z $(ls -A -- "$DX_REPO") ]] || fail "Existing SDK directory is incomplete: $DX_REPO"
            git -C "$DX_REPO" init -q
        fi
        git -C "$DX_REPO" fetch --depth 1 https://github.com/DEEPX-AI/dx-runtime.git "$DX_REVISION"
        git -C "$DX_REPO" -c filter.lfs.process="git-lfs filter-process" checkout --detach FETCH_HEAD
    fi
    if [[ ! -d "$DX_REPO/dx_app/src/python_example/common" ]]; then
        git -C "$DX_REPO" -c filter.lfs.process="git-lfs filter-process" submodule update --init --recursive -- dx_app
    fi
}

find_dx_python() {
    local candidate
    for candidate in "${DX_PYTHON:-}" "$DX_REPO/venv-dx-runtime/bin/python" /usr/bin/python3; do
        if [[ -x $candidate ]] && "$candidate" -c 'import dx_engine' >/dev/null 2>&1; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    return 1
}

install_dx() {
    local targets=() modules=() target_list
    lspci -Dn -d 1ff4: | awk 'END {exit !NR}' || fail "DEEPX PCIe device is missing (lspci -nn)"
    ensure_dx_checkout
    if [[ ! -c /dev/dxrt0 ]]; then
        if modinfo dx_dma_pcie >/dev/null 2>&1; then
            sudo modprobe dx_dma_pcie
            [[ -c /dev/dxrt0 ]] || fail "DX-M1 kernel module loaded without /dev/dxrt0; inspect board logs"
        else
            ensure_headers
            targets+=(dx_rt_npu_linux_driver)
            modules+=(dx_rt_npu_linux_driver)
        fi
    fi
    if ! find_dx_python >/dev/null; then
        targets+=(dx_rt)
        modules+=(dx_rt)
    fi
    if ((${#targets[@]} > 0)); then
        git -C "$DX_REPO" -c filter.lfs.process="git-lfs filter-process" submodule update --init --recursive -- "${modules[@]}"
        target_list=$(IFS=,; printf '%s' "${targets[*]}")
        bash "$DX_REPO/install.sh" "--target=$target_list" --skip-uninstall --venv-reuse --sanity-check=n
    fi
    DX_PYTHON=$(find_dx_python) || fail "DX-RT Python bindings are missing after installation"
    export DX_PYTHON DX_SUITE
    bash "$CAMERA_APP/install.sh" "$DX_SUITE"
    bash "$CAMERA_APP/download_models.sh" "$DX_SUITE"
    bash "$CAMERA_APP/install_myir_dxm1_camera_launcher.sh" "$CAMERA_APP"
}

prepare_helmet_app() {
    local site
    python3 -m venv --system-site-packages "$HELMET_APP/.venv"
    site=$("$DX_PYTHON" -c 'import dx_engine; from pathlib import Path; print(Path(dx_engine.__file__).resolve().parent.parent)')
    "$HELMET_APP/.venv/bin/python" - "$site" <<'PY'
from pathlib import Path
import site
import sys
(Path(site.getsitepackages()[0]) / "mec_dx_runtime.pth").write_text(sys.argv[1] + "\n")
PY
    "$HELMET_APP/.venv/bin/python" - <<'PY'
import cv2
import dx_engine
line = next(line for line in cv2.getBuildInformation().splitlines() if "GUI:" in line)
if line.split(":", 1)[1].strip().upper() in ("", "NONE", "NO"):
    raise SystemExit("Helmet demo requires GUI-enabled OpenCV")
PY
    if [[ ! -e "$HELMET_APP/cameras.json" ]]; then
        install -m 0600 "$HELMET_APP/cameras.example.json" "$HELMET_APP/cameras.json"
    fi
}

verify_install() {
    prepare_models --check
    [[ -c /dev/dxrt0 && -r /dev/dxrt0 && -w /dev/dxrt0 ]] ||
        fail "DX-M1 device is unavailable to this session. Reboot or log in again after driver/group changes, then rerun."
    (
        cd "$STT_APP"
        .venv/bin/python - "$NFS_DIR" "$FULL" <<'PY'
from pathlib import Path
import sys
import numpy as np
from engine import Engine
from whisper_engine import WhisperEngine

root = Path(sys.argv[1])
sample = (0.03 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
models = [(Engine, "SenseVoiceSmall-RK3576")]
if sys.argv[2] == "1":
    models.append((WhisperEngine, "Whisper-Base-RK3576"))
for engine_type, name in models:
    engine = engine_type(root / name)
    try:
        engine.transcribe(sample)
    finally:
        engine.close()
    print(f"[OK] {name} RKNN inference")
PY
    )
    bash "$CAMERA_APP/run.sh" --check-model-only
    if ((FULL)); then
        bash "$HELMET_APP/run_helmet_dual_ipcam.sh" --config "$HELMET_APP/cameras.example.json" --check-model
    fi
    echo '[OK] Model inference checks passed. Live audio and camera inputs can now be tested on the desktop.'
}

if [[ $MODE == verify-only ]]; then
    verify_install
    exit 0
fi

sudo apt-get update
sudo apt-get install -y ca-certificates curl git git-lfs openssh-client pciutils python3-venv
prepare_models
install_dx
install_rknn
if ((FULL)); then prepare_helmet_app; fi
verify_install
