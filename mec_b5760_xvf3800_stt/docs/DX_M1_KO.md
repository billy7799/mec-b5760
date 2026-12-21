# DX-M1에서 Whisper와 SenseVoiceSmall을 검토하는 절차

공개 DEEPX Model Zoo의 목록과 예제에서 두 STT용 DXNN 및 DX-M1 전용 실행 코드를 확인하지 못했습니다. DX-COM의 ONNX 컴파일 기능으로 진행할 수 있는 경로를 아래에 정리했습니다. **컴파일 성공, DX-M1에서 실행, 한국어 품질 유지, 전체 처리 시간 개선은 각각 확인**해야 합니다. 컴파일러의 연산 지원표에는 MatMul, 적용 조건이 있는 LayerNormalization·Gather·Softmax가 있습니다. 그래프의 실제 분할과 CPU 실행 구간은 변환 결과로 확인합니다.

| 모델 | 첫 실험 | 전체 파이프라인에서 확인할 사항 |
| --- | --- | --- |
| SenseVoiceSmall | RKNN용과 동일한 171×560 특징 입력 및 고정 길이 마스크로 encoder/CTC logits 그래프를 변환 | DX 출력 텐서 배치·축·dtype, 언어/ITN 임베딩, CTC 손실과 한국어 CER, RKNN 대비 p95 |
| Whisper Base | Whisper encoder 입력 `x`의 [1,80,2000] Mel 특징으로 encoder만 먼저 변환 | DX encoder와 ONNX CPU decoder 연결 결과, decoder의 정수 토큰 입력 및 51,865개 logits 처리, 토큰당 전송/실행 지연과 반복 횟수 |

## x86-64에서 DX-COM 실험

DX-COM 2.5.0 SDK의 독립 Python 가상 환경에서 진행합니다. `python -c 'import dx_com, onnx, onnxruntime, torch'`로 의존성을 점검합니다. RKNN 변환 환경과 DX-COM 환경은 각각 해당 SDK가 요구하는 의존성을 사용합니다.

Whisper ONNX 파일을 준비한 후, 실제 평가와 겹치지 않는 발화로 calibration TSV를 준비합니다. 30~100개의 다양한 한국어 발화를 권장합니다. 프로그램은 같은 Mel 전처리를 사용하며 decoder용 입력은 실제 ONNX 디코딩 과정에서 얻습니다.

```bash
python prepare_whisper.py ./Whisper-Base-RK3576
python whisper_dx_calibration.py ./Whisper-Base-RK3576 ./calibration.tsv ./dx_cal
python dx_probe.py ./Whisper-Base-RK3576/whisper_encoder_base_20s.onnx \
  --samples ./dx_cal/encoder --out ./dx_whisper_encoder
python dx_probe.py ./Whisper-Base-RK3576/whisper_decoder_base_20s.onnx \
  --samples ./dx_cal/decoder --out ./dx_whisper_decoder
```

`dx_probe.py 모델.onnx`만 실행하면 입출력 이름·shape·dtype과 연산 목록이 표시됩니다. 컴파일 모드는 static batch=1 그래프와 NPZ를 요구합니다. 각 NPZ 키는 ONNX 입력 이름, 값은 배치 축을 포함한 모델 입력과 같은 dtype의 배열입니다. 변환기는 공식 Python API와 torch DataLoader를 사용합니다. CLI의 일반 이미지 입력 데이터 경로는 이 오디오 그래프의 calibration에 사용하지 않습니다.

SenseVoiceSmall의 원본 ONNX는 가변 길이 `speech` 및 `speech_lengths` 입력을 사용합니다. 기존 RKNN 변환 스크립트에서 `speech_lengths=[171]`로 마스크를 계산하는 절차를 재현하고, 고정된 마스크를 상수로 접어 [1,171,560] 입력으로 다시 내보냅니다. 변환 후 `dx_probe.py`로 static shape를 확인합니다. 기존 `engine.py`의 전처리와 같은 DC 제거·fbank·스케일·prefix·패딩을 적용해 `speech` 특징 NPZ를 만든 뒤 컴파일을 시도합니다. 변환 출력이 NTV라면 CTC 함수의 [1,V,T] 계약에 맞춰 transpose합니다. 이 SenseVoice DXNN 준비는 그래프 변환 실험 단계입니다.

## MEC-B5760에서 확인

`lspci -nn`, `dxrt-cli -s`로 DX-M1과 드라이버 인식을 확인합니다. 컴파일 로그와 DX-Runtime의 실제 입출력 텐서 정보로 CPU 구간, 타입, 메모리 배치를 확인하고, 같은 특징에서 ONNX 출력과 DXNN 출력을 비교합니다. Whisper encoder만 변환했다면 CPU decoder를 포함한 전체 처리 시간을 측정하고 결과를 하이브리드 구성으로 표시합니다. DX-M1 경로의 모델 파일과 장치 추론 검증이 완료된 후 앱 후보로 비교할 수 있습니다.

- [DEEPX DX-ModelZoo](https://github.com/DEEPX-AI/dx-modelzoo)
- [DX-COM Python API와 사용자 정의 DataLoader](https://github.com/DEEPX-AI/dx-compiler/blob/main/source/docs/02_06_Execution_of_DX-COM.md)
- [DX-COM 연산 지원 조건](https://github.com/DEEPX-AI/dx-compiler/blob/main/source/docs/03_Building_Models.md)
