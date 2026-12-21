#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export HELMET_PYTHON="$HOME/nfs/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python"
exec bash ./run_helmet_dual_ipcam.sh "$@"
