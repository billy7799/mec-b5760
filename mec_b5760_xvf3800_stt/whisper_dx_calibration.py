#!/usr/bin/env python3
"""Create Whisper encoder and decoder calibration NPZ files from real utterances."""
import argparse
from pathlib import Path

import numpy as np

from benchmark import load_clips, normalize
from whisper_engine import LANGUAGES, WhisperEngine


class RecordedGraph:
    def __init__(self, graph, directory, limit):
        self.graph = graph
        self.directory = directory
        self.limit = limit
        self.index = 0
        directory.mkdir()

    def run(self, *inputs):
        if self.index < self.limit:
            values = dict(zip(self.graph.names, inputs))
            np.savez_compressed(self.directory / f"{self.index:04d}.npz", **values)
            self.index += 1
        return self.graph.run(*inputs)

    def close(self):
        self.graph.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--language", default="ko", choices=LANGUAGES)
    args = parser.parse_args()
    clips = [clip for clip in load_clips(args.manifest) if normalize(clip[1])]
    if args.out.exists():
        parser.error("새 출력 폴더를 지정하세요.")
    engine = WhisperEngine(args.model_dir, cpu=True)
    try:
        args.out.mkdir(parents=True)
        engine.encoder = RecordedGraph(engine.encoder, args.out / "encoder", limit=100)
        engine.decoder = RecordedGraph(engine.decoder, args.out / "decoder", limit=100)
        for name, _, audio, _ in clips:
            engine.transcribe(audio, args.language)
            print(name, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
