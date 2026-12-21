"""Backend selection shared by the desktop app and the benchmark."""
SENSEVOICE = "sensevoice-rknn"
WHISPER = "whisper-rknn"
WHISPER_CPU = "whisper-onnx-cpu"
LABELS = {
    SENSEVOICE: "SenseVoiceSmall · RK3576 NPU",
    WHISPER: "Whisper Base · RK3576 NPU",
    WHISPER_CPU: "Whisper Base · CPU ONNX (진단)",
}


def open_engine(kind, directory):
    if kind == SENSEVOICE:
        from engine import Engine

        return Engine(directory)
    if kind in (WHISPER, WHISPER_CPU):
        from whisper_engine import WhisperEngine

        return WhisperEngine(directory, cpu=kind == WHISPER_CPU)
    raise ValueError(f"알 수 없는 STT 엔진: {kind}")
