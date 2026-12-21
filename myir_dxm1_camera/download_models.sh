#!/usr/bin/env bash
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -gt 0 ]]; then SDK_DIR=$1
elif [[ -n "${DX_SUITE:-}" ]]; then SDK_DIR=$DX_SUITE
elif [[ -f "$APP_DIR/sdk_path.txt" ]]; then IFS= read -r SDK_DIR < "$APP_DIR/sdk_path.txt"
else SDK_DIR=/home/myir/nfs/dx-all-suite; fi
MODEL_DIR="$SDK_DIR/workspace/res/models/models-2_5_0"
mkdir -p "$MODEL_DIR"
# Exact URLs from DEEPX-AI/dx_app scripts/modelzoo_manifest.json (2_5_0).
for name in yolov5-s_640x640.dxnn scrfd-500m_640x640.dxnn arcface_iresnet50_112x112_ms1m.dxnn; do
  if [[ -s "$MODEL_DIR/$name" ]]; then echo "[SKIP] $name"; continue; fi
  echo "[DOWNLOAD] $name"
  part=$(mktemp "$MODEL_DIR/.download-XXXXXX")
  if curl --fail --location --retry 3 --connect-timeout 20 --output "$part" "https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/$name"; then
    [[ -s "$part" ]] || { rm -f "$part"; exit 1; }
    mv -- "$part" "$MODEL_DIR/$name"
  else rm -f "$part"; exit 1; fi
done
sha256sum "$MODEL_DIR/"{yolov5-s_640x640,scrfd-500m_640x640,arcface_iresnet50_112x112_ms1m}.dxnn
