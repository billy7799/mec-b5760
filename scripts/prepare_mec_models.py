#!/usr/bin/env python3
"""Prepare the model files used by the MEC-B5760 demos."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

REPO = Path(__file__).resolve().parents[1]
SENSE_DIR = "SenseVoiceSmall-RK3576"
SENSE_REVISION = "671ee310a44c8b95c70602bde9c03b78fdfbd1cb"
SENSE_SOURCE = "https://huggingface.co/harvestsu/sensevoice-rknn"
SENSE_MODEL = "sense-voice-encoder.rknn"
SENSE_FILES = {
    SENSE_MODEL: "2c4cd5a5723a27e35379e3c9d7fd784071a6965caa0586ec09e4fd6ffacfeaf6",
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    "embedding.npy": "83cf1fc5680fdf6d7edb411be5ce351cad4eca03b29a5bf5050aa19dfcc12267",
    "chn_jpn_yue_eng_ko_spectok.bpe.model": "aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8",
}
WHISPER_DIR = "Whisper-Base-RK3576"
HELMET_MODEL = Path("helmet_demo/helmet_ipcam_dxm1/models/helmet_yolo11n.dxnn")
HELMET_HASH = "66395d0082b756cca8715f98d57b991bf522c6b1988e2aece9819d9ab4395be0"


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def prepare(dest, expected, *, url=None, assets=None, board=None, relative=None, check=False):
    if dest.exists() or check:
        verify(dest, expected)
        return
    if not (url or assets or board):
        raise FileNotFoundError(f"{dest}: select --assets-dir or --source-board")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        downloaded = Path(tmp) / dest.name
        print(f"[MODEL] {dest.name}", flush=True)
        if url:
            subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                            "--connect-timeout", "20", "--max-time", "1800",
                            "--output", str(downloaded), url], check=True)
        elif assets:
            shutil.copyfile(assets / relative, downloaded)
        else:
            subprocess.run(["scp", "--", f"{board}:nfs/{relative.as_posix()}",
                            str(downloaded)], check=True)
        verify(downloaded, expected)
        downloaded.replace(dest)


def ensure_manifest(path, manifest, check):
    if path.exists() or check:
        actual = json.loads(path.read_text())
        if any(actual.get(key) != value for key, value in manifest.items()):
            raise ValueError(f"Model manifest mismatch: {path}")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(manifest, indent=2) + "\n")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nfs-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assets-dir", type=Path)
    source.add_argument("--source-board")
    parser.add_argument("--full", action="store_true", help="Also prepare Whisper and helmet models")
    parser.add_argument("--check", action="store_true", help="Verify existing files only")
    args = parser.parse_args()
    if args.source_board and not re.fullmatch(r"[\w][\w.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*", args.source_board, re.ASCII):
        parser.error("--source-board expects user@IPv4 or user@hostname")
    root = args.nfs_dir.resolve()
    model_dir = root / SENSE_DIR
    for name, digest in SENSE_FILES.items():
        source_name = "sense-voice-encoder.rk3576.fp16-scaled.t172.rknn" if name == SENSE_MODEL else name
        url = f"{SENSE_SOURCE}/resolve/{SENSE_REVISION}/{source_name}"
        local = Path(SENSE_DIR) / name
        if args.assets_dir and (args.assets_dir / local).is_file():
            prepare(model_dir / name, digest, assets=args.assets_dir, relative=local, check=args.check)
        else:
            prepare(model_dir / name, digest, url=url, check=args.check)
    ensure_manifest(model_dir / "model_config.json", {
        "target_platform": "rk3576", "input_frames": 172, "output_layout": "NTV",
        "frontend": "t172", "sha256": SENSE_FILES[SENSE_MODEL],
    }, args.check)

    if args.full:
        manifest = json.loads((REPO / WHISPER_DIR / "whisper_manifest.json").read_text())
        for name, digest in manifest["sha256"].items():
            if name.endswith(".onnx"):
                continue
            relative = Path(WHISPER_DIR) / name
            prepare(root / relative, digest, assets=args.assets_dir, board=args.source_board,
                    relative=relative, check=args.check)
        ensure_manifest(root / WHISPER_DIR / "whisper_manifest.json", {
            "target": "rk3576",
        }, args.check)
        prepare(REPO / HELMET_MODEL, HELMET_HASH, assets=args.assets_dir,
                board=args.source_board, relative=HELMET_MODEL, check=args.check)
    print("[OK] Model SHA-256 checks passed")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"[MODEL ERROR] {error}") from None
