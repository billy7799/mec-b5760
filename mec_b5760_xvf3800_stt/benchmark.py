#!/usr/bin/env python3
"""Compare STT engines using the same annotated WAV clips."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter
import unicodedata
import wave

import numpy as np

from backends import LABELS, SENSEVOICE, WHISPER, open_engine
from core import RATE


def normalize(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if unicodedata.category(ch)[0] in ("L", "N"))


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for num, ref_char in enumerate(reference, 1):
        next_row = [num]
        for index, hyp_char in enumerate(hypothesis, 1):
            next_row.append(min(row[index] + 1, next_row[-1] + 1,
                                row[index - 1] + (ref_char != hyp_char)))
        row = next_row
    return row[-1]


def load_clips(manifest):
    clips = []
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not {"wav", "reference"}.issubset(reader.fieldnames):
            raise ValueError("TSV에는 wav, reference 열이 필요합니다.")
        for line, entry in enumerate(reader, 2):
            if not entry["wav"] or entry["reference"] is None:
                raise ValueError(f"TSV {line}행의 wav/reference 필드를 확인하세요.")
            path = (manifest.parent / entry["wav"]).expanduser().resolve()
            with wave.open(str(path), "rb") as wav:
                if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (RATE, 2, 1):
                    raise ValueError(f"{path}: 16 kHz / 16-bit / mono PCM WAV 필요")
                if not RATE // 2 <= wav.getnframes() <= 8 * RATE:
                    raise ValueError(f"{path}: 발화 또는 무음 파일을 0.5~8초로 준비하세요.")
                pcm = wav.readframes(wav.getnframes())
                if len(pcm) != 2 * wav.getnframes():
                    raise ValueError(f"{path}: WAV의 PCM 데이터가 잘렸습니다.")
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            clips.append((entry["wav"], entry["reference"], audio, hashlib.sha256(pcm).hexdigest()))
    if not clips:
        raise ValueError("TSV에 평가할 녹음이 없습니다.")
    if not any(normalize(ref) for _, ref, _, _ in clips):
        raise ValueError("정확도 평가용 정답 문장이 최소 1개 필요합니다.")
    return clips


def measure(kind, model_dir, clips, language, repeats):
    rows = []
    started = perf_counter()
    engine = open_engine(kind, model_dir)
    init = perf_counter() - started
    speech = next(clip for clip in clips if normalize(clip[1]))
    try:
        engine.transcribe(speech[2], language, False)
        for wav, reference, audio, digest in clips:
            hypotheses = []
            latency = []
            for _ in range(repeats):
                start = perf_counter()
                hypotheses.append(engine.transcribe(audio, language, False))
                latency.append(perf_counter() - start)
            ref = normalize(reference)
            hyp = normalize(hypotheses[0])
            duration = len(audio) / RATE
            rows.append({
                "wav": wav, "pcm_sha256": digest, "reference": reference,
                "hypothesis": hypotheses[0], "repeat_hypotheses_match": len(set(hypotheses)) == 1,
                "audio_seconds": duration, "latency_seconds": latency,
                "median_rtf": median(latency) / duration, "reference_chars": len(ref),
                "edit_errors": edit_distance(ref, hyp) if ref else None,
                "silence_false_positive": bool(hyp) if not ref else None,
            })
    finally:
        engine.close()
    edits = sum(row["edit_errors"] or 0 for row in rows)
    reference_chars = sum(row["reference_chars"] for row in rows)
    return {
        "label": LABELS[kind], "model_dir": str(model_dir), "initialization_seconds": init,
        "cer_percent": 100 * edits / reference_chars,
        "reference_chars": reference_chars, "character_errors": edits,
        "exact_matches": sum(row["edit_errors"] == 0 for row in rows),
        "speech_clips": sum(row["reference_chars"] > 0 for row in rows),
        "silence_false_positives": sum(row["silence_false_positive"] is True for row in rows),
        "silence_clips": sum(row["silence_false_positive"] is not None for row in rows),
        "p50_latency_seconds": float(np.percentile([t for row in rows for t in row["latency_seconds"]], 50)),
        "p95_latency_seconds": float(np.percentile([t for row in rows for t in row["latency_seconds"]], 95)),
        "median_rtf": median(row["median_rtf"] for row in rows),
        "clips": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sense-dir", type=Path, default=Path.home() / "nfs/SenseVoiceSmall-RK3576")
    parser.add_argument("--whisper-dir", type=Path, default=Path.home() / "nfs/Whisper-Base-RK3576")
    parser.add_argument("--backend", action="append", choices=list(LABELS))
    parser.add_argument("--language", default="ko", choices=("ko", "en", "zh", "ja"))
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11), metavar="1-10")
    parser.add_argument("--out", type=Path, default=Path("data/benchmark.json"))
    args = parser.parse_args()
    clips = load_clips(args.manifest)
    results = {}
    for kind in dict.fromkeys(args.backend or (SENSEVOICE, WHISPER)):
        directory = (args.sense_dir if kind == SENSEVOICE else args.whisper_dir).expanduser().resolve()
        try:
            result = measure(kind, directory, clips, args.language, args.repeats)
            results[kind] = result
            print(f'{kind}: CER {result["cer_percent"]:.2f}% | '
                  f'p50 {result["p50_latency_seconds"]:.3f}s | p95 {result["p95_latency_seconds"]:.3f}s | '
                  f'RTF {result["median_rtf"]:.3f} | 무음 오인식 '
                  f'{result["silence_false_positives"]}/{result["silence_clips"]}', flush=True)
        except Exception as exc:
            print(f"{kind}: {exc}", file=sys.stderr)
            results[kind] = {"error": str(exc)}
    document = {"language": args.language, "itn": False, "repeats": args.repeats, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"결과: {args.out}")
    return int(any("error" in result for result in results.values()))


if __name__ == "__main__":
    sys.exit(main())
