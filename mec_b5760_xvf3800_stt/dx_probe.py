#!/usr/bin/env python3
"""Inspect an ONNX graph and optionally attempt DX-COM 2.5 compilation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def describe(graph):
    import onnx

    def view(value):
        tensor = value.type.tensor_type
        return {
            "name": value.name,
            "type": onnx.TensorProto.DataType.Name(tensor.elem_type),
            "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param or "?"
                      for d in tensor.shape.dim],
        }

    constants = {weight.name for weight in graph.initializer}
    return {
        "inputs": [view(item) for item in graph.input if item.name not in constants],
        "outputs": [view(item) for item in graph.output],
        "operators": dict(sorted(Counter(node.op_type for node in graph.node).items())),
    }


def calibration_loader(paths, expected):
    import torch

    class Calibration(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, index):
            with np.load(paths[index], allow_pickle=False) as arrays:
                if set(arrays.files) != {item["name"] for item in expected}:
                    raise ValueError(f"{paths[index]}: ONNX 입력 이름 불일치")
                sample = {}
                for item in expected:
                    value = arrays[item["name"]]
                    dtype = {
                        "FLOAT": np.float32, "FLOAT16": np.float16, "INT32": np.int32,
                        "INT64": np.int64, "BOOL": np.bool_,
                    }.get(item["type"])
                    if value.shape != tuple(item["shape"]) or dtype is None or value.dtype != dtype:
                        raise ValueError(f"{paths[index]}: {item['name']} shape/dtype 불일치 "
                                         f"{value.shape}/{value.dtype} vs {item}")
                    if not np.isfinite(value).all():
                        raise ValueError(f"{paths[index]}: calibration NaN/Inf")
                    sample[item["name"]] = torch.from_numpy(np.array(value[0], copy=True))
            return sample

    dataset = Calibration()
    for index in range(len(dataset)):
        dataset[index]
    return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--samples", type=Path, help="실제 음성에서 만든 입력 NPZ 폴더")
    parser.add_argument("--out", type=Path, help="DX-COM 신규 출력 폴더")
    args = parser.parse_args()
    if bool(args.samples) != bool(args.out):
        parser.error("--samples와 --out를 함께 지정하세요.")
    import onnx

    model = args.onnx.resolve()
    proto = onnx.load(model, load_external_data=False)
    summary = describe(proto.graph)
    del proto
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not args.samples:
        return
    for item in summary["inputs"]:
        if not item["shape"] or item["shape"][0] != 1 or any(
            not isinstance(dim, int) or dim <= 0 for dim in item["shape"]
        ):
            parser.error(f"입력은 batch=1 고정 shape이어야 합니다. {item}")
    if args.out.exists():
        parser.error("변환 결과 보호를 위해 새 --out 폴더를 지정하세요.")
    paths = sorted(args.samples.glob("*.npz"))
    if not paths:
        parser.error("입력 NPZ가 없습니다.")
    import dx_com

    loader = calibration_loader(paths, summary["inputs"])
    args.out.mkdir(parents=True)
    dx_com.compile(model=str(model), output_dir=str(args.out.resolve()), dataloader=loader,
                   calibration_num=min(100, len(paths)), use_gpu=False, gen_log=True)
    outputs = sorted(args.out.rglob("*.dxnn"))
    if not outputs:
        raise RuntimeError("DX-COM 결과에 .dxnn 파일이 없습니다.")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
