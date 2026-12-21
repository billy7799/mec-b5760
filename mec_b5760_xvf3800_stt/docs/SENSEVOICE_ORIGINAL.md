# SenseVoiceSmall RK3576 모델 준비

이미 정상 동작한 RK3576 모델 폴더를 그대로 지정하는 방법이 가장 빠릅니다. 이 패키지는 기존 171-frame, [1,V,T] 출력 모델과 frontend 파일 구성을 사용합니다. 171개 위치 중 4개는 언어 및 ITN 임베딩에 사용합니다.

기존 모델을 다시 만들어야 할 경우 x86-64 Ubuntu의 Python 가상 환경에서 RKNN-Toolkit2를 설치합니다. 변환 시 보드 런타임과 호환되는 버전을 사용합니다.

```bash
cd mec_b5760_xvf3800_stt
python -m pip install 'rknn-toolkit2==2.3.2' 'onnx==1.17.0' 'setuptools<81' onnxscript onnxruntime
python prepare_model.py "$PWD/SenseVoiceSmall-RK3576" --with-onnx
python convert_rk3576.py "$PWD/SenseVoiceSmall-RK3576"
```

`prepare_model.py`는 모델 소스 저장소를 커밋으로 고정하고 언어 임베딩, SentencePiece, CMVN, 특징 추출 코드와 ONNX를 내려받습니다. ONNX 크기는 약 937 MB입니다. 변환 스크립트는 대상 SoC를 `rk3576`으로 바꾸고 모델 및 SHA256 검사용 `model_config.json`을 생성합니다. 변환된 `.rknn`, manifest와 특징 추출 파일들을 보드의 `~/nfs/SenseVoiceSmall-RK3576`에 복사합니다. 보드에서 소스 ONNX는 필요하지 않습니다.

다음 명령을 비교 앱 폴더에서 실행하면 모델 폴더의 파일 유무, manifest 및 SHA256을 검사할 수 있습니다. 기존 manifest 없는 폴더의 실제 대상 SoC는 RKNN 초기화 및 모델 추론에서 검증합니다.

```bash
.venv/bin/python -c "from engine import verify_model; print(verify_model('~/nfs/SenseVoiceSmall-RK3576'))"
```

- [SenseVoiceSmall-RKNN2 원본 및 변환 가이드](https://huggingface.co/ThomasTheMaker/SenseVoiceSmall-RKNN2)

## 보드의 172-frame 모델

보드에 설치된 172-frame 조합은 [harvestsu/sensevoice-rknn의 고정 리비전](https://huggingface.co/harvestsu/sensevoice-rknn/tree/671ee310a44c8b95c70602bde9c03b78fdfbd1cb)에서 제공한 RK3576 모델과 디코딩 자산을 사용합니다. 기존 보드가 있다면 모델, 디코딩 자산 및 `model_config.json`이 포함된 폴더를 함께 복사합니다. 앱이 찾는 인코더 파일명은 `sense-voice-encoder.rknn`입니다.

```json
{
  "target_platform": "rk3576",
  "input_frames": 172,
  "output_layout": "NTV",
  "frontend": "t172",
  "sha256": "2c4cd5a5723a27e35379e3c9d7fd784071a6965caa0586ec09e4fd6ffacfeaf6"
}
```

SHA-256은 보드에 설치된 모델의 값입니다. 다른 체크포인트를 가져오는 경우 모델의 대상 SoC와 입출력 사양을 먼저 확인합니다.
