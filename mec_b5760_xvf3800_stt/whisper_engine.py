"""Rockchip Whisper base-20s with multilingual byte-level decoding."""
import base64
import logging
from pathlib import Path

import numpy as np

from core import RATE

log = logging.getLogger(__name__)
LANGUAGES = {"ko": 50264, "en": 50259, "zh": 50260, "ja": 50266}
EOT = 50257
MAX_SAMPLES = 20 * RATE
CONTEXT = 12
MAX_GENERATED = 96
GRAPH_NAMES = ("whisper_encoder_base_20s", "whisper_decoder_base_20s")


def log_mel(audio, filters):
    """Match the Model Zoo frontend: centered STFT, then zero-pad the mel."""
    audio = np.asarray(audio, dtype=np.float32)[:MAX_SAMPLES]
    centered = np.pad(audio, 200, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:-1]
    window = np.hanning(401)[:-1].astype(np.float32)
    power = (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).astype(np.float32)
    mel = filters @ power.T
    mel = np.log10(np.maximum(mel, 1e-10))
    mel = (np.maximum(mel, mel.max() - 8) + 4) / 4
    result = np.zeros((1, 80, 2000), dtype=np.float32)
    result[0, :, :mel.shape[1]] = mel
    return result


class RknnGraph:
    def __init__(self, path):
        from rknnlite.api import RKNNLite

        self.model = RKNNLite(verbose=False)
        try:
            rc = self.model.load_rknn(str(path))
            if rc:
                raise RuntimeError(f"{path.name}: load_rknn rc={rc}")
            rc = self.model.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
            if rc:
                raise RuntimeError(f"{path.name}: init_runtime rc={rc}")
        except Exception:
            self.model.release()
            raise

    def run(self, *inputs):
        outputs = self.model.inference(inputs=list(inputs))
        if outputs is None or len(outputs) != 1:
            raise RuntimeError("Whisper RKNN 출력 누락")
        return outputs[0]

    def close(self):
        self.model.release()


class OnnxGraph:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = [item.name for item in self.session.get_inputs()]

    def run(self, *inputs):
        return self.session.run(None, dict(zip(self.names, inputs)))[0]

    def close(self):
        self.session = None


class WhisperEngine:
    def __init__(self, directory, cpu=False):
        root = Path(directory).expanduser().resolve()
        suffix, graph = (".onnx", OnnxGraph) if cpu else (".rknn", RknnGraph)
        paths = [root / (name + suffix) for name in GRAPH_NAMES]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.filters = np.loadtxt(root / "mel_80_filters.txt", dtype=np.float32).reshape(80, 201)
        self.vocab = {}
        for line in (root / "vocab_zh.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split(maxsplit=1)
            token = int(parts[0])
            if token < EOT:
                encoded = parts[1].strip() if len(parts) == 2 else ""
                self.vocab[token] = base64.b64decode(encoded) if encoded not in {"", "="} else b" "
            elif token in LANGUAGES.values():
                # The file labels token IDs for the multilingual Whisper checkpoint.
                expected = next(key for key, value in LANGUAGES.items() if value == token)
                if parts[1] != f"<|{expected}|>":
                    raise ValueError(f"Whisper 언어 토큰 불일치: {token}")
        if len(self.vocab) != EOT:
            raise ValueError("Whisper 다국어 vocabulary 항목 수 불일치")
        self.encoder = graph(paths[0])
        try:
            self.decoder = graph(paths[1])
        except Exception:
            self.encoder.close()
            raise

    def transcribe(self, audio, language="ko", itn=False):
        if language not in LANGUAGES:
            raise ValueError("Whisper는 ko/en/zh/ja 고정 언어를 지원합니다.")
        wave = np.asarray(audio, dtype=np.float32)
        if wave.ndim != 1 or not np.isfinite(wave).all():
            raise ValueError("Invalid mono waveform")
        results = []
        for offset in range(0, len(wave), MAX_SAMPLES):
            chunk = wave[offset:offset + MAX_SAMPLES]
            if len(chunk) < 1600 or np.max(np.abs(chunk)) < 1e-5:
                continue
            features = self.encoder.run(log_mel(chunk, self.filters))
            if not np.isfinite(features).all():
                raise RuntimeError("Whisper encoder에 비정상 값이 있습니다.")
            features = np.ascontiguousarray(features, dtype=np.float32)
            results.append(self.decode(features, LANGUAGES[language]))
        return " ".join(" ".join(results).split())

    def decode(self, features, language_token):
        prompt = [50258, language_token, 50359, 50363]
        context = prompt * (CONTEXT // len(prompt))
        generated = []
        pop_index = CONTEXT
        for _ in range(MAX_GENERATED):
            tokens = np.asarray([context], dtype=np.int64)
            logits = np.asarray(self.decoder.run(tokens, features))
            if logits.ndim < 1 or logits.shape[-1] <= EOT:
                raise RuntimeError(f"Whisper decoder logits shape: {logits.shape}")
            scores = logits.reshape(-1, logits.shape[-1])[-1, :EOT + 1]
            if not np.isfinite(scores).all():
                raise RuntimeError("Whisper decoder에 비정상 값이 있습니다.")
            token = int(np.argmax(scores))
            if token == EOT:
                break
            generated.append(token)
            context.append(token)
            pop_index = max(len(prompt), pop_index - 1)
            context.pop(pop_index)
        else:
            log.warning("Whisper reached %d tokens without EOT", MAX_GENERATED)
        return b"".join(self.vocab[token] for token in generated).decode("utf-8", errors="replace").strip()

    def close(self):
        try:
            self.decoder.close()
        finally:
            self.encoder.close()
