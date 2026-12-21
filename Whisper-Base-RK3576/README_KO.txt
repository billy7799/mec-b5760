Whisper Base 다국어 · RK3576 RKNN FP16 모델
Rockchip Model Zoo의 Whisper Base 20초 ONNX encoder와 decoder를
RKNN-Toolkit2 2.3.2 / ONNX 1.17.0으로 rk3576 대상에 변환했습니다.

사용: 보드에서 ~/nfs 아래에 디렉터리를 풀고 MEC-B5760 XVF3800 STT 앱의
Whisper Base · RK3576 NPU 엔진에서 이 폴더를 지정합니다.
CPU ONNX 진단은 원본 ONNX 두 개를 별도로 준비해야 합니다.

보드 런타임 초기화 및 실기 성능은 검증 대기 상태입니다.
변환기에서 decoder 빌드 중 "Unkown op target: 0"를 기록하고
encoder와 decoder를 모두 내보냈습니다.

Rockchip Model Zoo:
https://github.com/airockchip/rknn_model_zoo/tree/837db8e992815ff8647eadb709f07067f4bc3a71/examples/whisper
OpenAI Whisper:
https://github.com/openai/whisper
