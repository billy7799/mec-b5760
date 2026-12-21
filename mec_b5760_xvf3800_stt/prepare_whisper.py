#!/usr/bin/env python3
"""Download fixed Rockchip Model Zoo inputs and optionally compile on x86_64."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

from whisper_engine import GRAPH_NAMES

ZOO_REVISION = "837db8e992815ff8647eadb709f07067f4bc3a71"
ZOO_URL = f"https://raw.githubusercontent.com/airockchip/rknn_model_zoo/{ZOO_REVISION}/examples/whisper/model"
ONNX_URL = "https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/whisper"
EXPECTED_ZOO_ASSETS = ("mel_80_filters.txt", "vocab_zh.txt")
ASSETS = {
    "mel_80_filters.txt": (402001, "dab781aec9ccef394d53fdca80977939a21fb8990af8add3b463c548396cb636"),
    "vocab_zh.txt": (841706, "d04f1423550ba73e41c1e2ca6254ae5cb2c9c01f735cd09c60c21f93c34f6eab"),
    "whisper_encoder_base_20s.onnx": (81395931, "bb3b84cae0bbecf22d07f3dc1406390edcb4e2efcaa90db996816538294c3e09"),
    "whisper_decoder_base_20s.onnx": (313437374, "c7dae5e7685050babf92babeca09cf25e40fb3b394265c34b501afe2270cfd18"),
}


def download(url, dest):
    expected_size, expected_hash = ASSETS[dest.name]
    if dest.is_file() and dest.stat().st_size:
        if dest.stat().st_size != expected_size or digest(dest) != expected_hash:
            raise ValueError(f"{dest}: 기존 파일 검증 실패. 새 모델 폴더를 지정하세요.")
        return
    print("Download", url, flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        local = Path(temporary) / dest.name
        subprocess.run(["curl", "-fL", "--retry", "3", "--retry-all-errors", "--connect-timeout",
                        "20", "--max-time", "1200", "-o", str(local), url], check=True)
        if local.stat().st_size != expected_size or digest(local) != expected_hash:
            raise ValueError(f"{dest.name}: 다운로드 검증 실패")
        local.replace(dest)


def digest(path):
    import hashlib

    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def convert(root, name):
    from rknn.api import RKNN

    source = root / (name + ".onnx")
    destination = root / (name + ".rknn")
    if destination.exists():
        raise FileExistsError(f"기존 변환 파일 보호: {destination}. 새 폴더를 사용하세요.")
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        local = Path(temporary) / destination.name
        rknn = RKNN(verbose=False)
        try:
            for step, options in (
                (rknn.config, {"target_platform": "rk3576"}),
                (rknn.load_onnx, {"model": str(source)}),
                (rknn.build, {"do_quantization": False}),
                (rknn.export_rknn, {"export_path": str(local)}),
            ):
                rc = step(**options)
                if rc:
                    raise RuntimeError(f"{name}: {step.__name__} rc={rc}")
        finally:
            rknn.release()
        local.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--convert-rk3576", action="store_true")
    args = parser.parse_args()
    if args.convert_rk3576:
        if platform.machine() != "x86_64":
            parser.error("Whisper 모델 변환은 x86_64 RKNN-Toolkit2 환경에서 실행하세요.")
        from rknn.api import RKNN  # Check toolkit before downloading model files.
    root = args.directory.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.convert_rk3576 and any((root / (n + ".rknn")).exists() for n in GRAPH_NAMES):
        parser.error("변환 파일이 이미 있습니다. 새 폴더에서 재변환하세요.")
    for asset in EXPECTED_ZOO_ASSETS:
        download(f"{ZOO_URL}/{asset}", root / asset)
    for name in GRAPH_NAMES:
        download(f"{ONNX_URL}/{name}.onnx", root / (name + ".onnx"))
    if args.convert_rk3576:
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            staging = Path(temporary)
            for name in GRAPH_NAMES:
                source = root / (name + ".onnx")
                (staging / source.name).symlink_to(source)
                convert(staging, name)
            for name in GRAPH_NAMES:
                (staging / (name + ".rknn")).replace(root / (name + ".rknn"))
    paths = (*EXPECTED_ZOO_ASSETS, *(n + ".onnx" for n in GRAPH_NAMES))
    if args.convert_rk3576:
        paths += tuple(n + ".rknn" for n in GRAPH_NAMES)
    manifest = {
        "model_zoo_revision": ZOO_REVISION,
        "target": "rk3576" if args.convert_rk3576 else None,
        "sha256": {name: ASSETS[name][1] if name in ASSETS else digest(root / name) for name in paths},
    }
    (root / "whisper_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Ready:", root)


if __name__ == "__main__":
    main()
