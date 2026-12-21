# MEC-B5760용 ReSpeaker XVF3800 한국어 STT

MYIR MEC-B5760, RK3576, Ubuntu 22.04 ARM64용 데스크톱 앱입니다. 기존 XVF3800 앱의 마이크 입력, 음성 방향(DOA), WAV 녹음·재생, 파일 인식과 로그 기능을 사용합니다. 음성은 로컬에서 처리합니다. Git에서 받은 앱 소스에 기존 SenseVoice 모델과 Python 환경을 연결할 수 있습니다.

## 모델과 가속기

| 모델 | RK3576 내장 NPU | DEEPX DX-M1 |
| --- | --- | --- |
| SenseVoiceSmall | 앱 기본값. 기존 171-frame RK3576 모델과 임베딩, fbank, SentencePiece 파일을 사용합니다. 인코더와 CTC logits 계산은 RKNN, 음성 특징과 CTC 후처리는 CPU입니다. | 실험 후보 1. 고정 길이 그래프를 만든 뒤 실제 음성 특징으로 정량화하고 DX-COM 분할 결과 및 CTC 정확도를 확인해야 합니다. |
| Whisper Base 다국어 | Rockchip Model Zoo 20초 FP16 encoder/decoder를 RK3576으로 변환합니다. 앱이 한국어 토큰과 다국어 UTF-8 디코딩을 제공합니다. VAD와 Mel 특징, 토큰 선택은 CPU에서 처리합니다. | 실험 후보 2. encoder 단독부터 시도합니다. decoder까지 가속하려면 정수 토큰 입력, 두 입력, 51,865개 어휘 logits와 반복 실행 비용을 별도로 확인해야 합니다. |
| Whisper Base CPU ONNX | ONNX 파일을 이용해 변환 전 결과를 확인하는 진단 항목입니다. | 모델·토크나이저 또는 RKNN 변환 품질을 구분할 때 동일 Whisper 그래프의 CPU 결과를 참고합니다. |

공개된 Whisper 예제 UI는 영어·중국어를 제공하며, 이 앱에서 사용하는 Whisper 언어는 한국어·영어·중국어·일본어입니다. 20초 그래프와 12-token 입력을 사용하는 Rockchip 경량 예제 계열이므로, OpenAI 기준 Python 구현이나 Whisper Small의 품질과 속도를 그대로 대표하지 않습니다. SenseVoiceSmall의 제품명에 있는 Small은 Whisper 모델 크기 분류와 독립적입니다. DX-M1 두 경로의 검토 및 실험 절차는 [DX-M1 변환 검토](docs/DX_M1_KO.md)에 있습니다.

## 1. 보드에서 설치

기존 `~/nfs/myir_xvf3800_stt/.venv`가 동작하는 경우 다음을 실행합니다. 다른 위치의 기존 앱은 `bash reuse_install.sh /경로/기존앱`으로 연결합니다. 런처 이름은 **MEC-B5760 XVF3800 STT 비교**입니다.

```bash
cd mec_b5760_xvf3800_stt
bash reuse_install.sh
bash diagnose.sh
bash run.sh
```

새로 설치할 때는 `bash install.sh /path/to/rknn_toolkit_lite2-...-aarch64.whl`을 실행합니다. 기존 보드에서 검증된 Lite2 wheel 및 BSP 런타임을 사용합니다. USB 그룹 권한을 새로 적용했으면 로그아웃 후 다시 로그인하고 마이크를 연결합니다.

모델 기본 경로는 `~/nfs/SenseVoiceSmall-RK3576`, `~/nfs/Whisper-Base-RK3576`입니다. 다른 경로는 GUI에서 선택하거나 `bash run.sh --model-dir /경로/SenseVoice --whisper-dir /경로/Whisper`로 지정합니다. SenseVoice 모델 폴더에는 `sense-voice-encoder.rknn`, `embedding.npy`, `am.mvn`, `chn_jpn_yue_eng_ko_spectok.bpe.model`이 필요합니다. 171-frame 모델에는 `sensevoice_rknn.py`도 필요합니다. 보드에서 사용한 172-frame 모델은 `frontend: t172`, `input_frames: 172`, `output_layout: NTV`가 기록된 모델 자체의 `model_config.json`을 함께 사용합니다. `model_config.json`이 있으면 RK3576과 SHA256을 검사합니다. RK3588용 RKNN을 넣으면 RK3576에서 초기화에 실패합니다.

## 2. Whisper 모델 준비

제공된 `whisper_base_rk3576_models.zip`을 함께 받았다면 보드에서 `cd ~/nfs && unzip whisper_base_rk3576_models.zip`을 실행합니다. 기존 Whisper 모델 폴더가 있으면 별도의 새 폴더로 풀고 GUI에서 지정합니다.

직접 변환하려면 Ubuntu x86-64 개발 PC에서 **보드 런타임과 호환되는 RKNN-Toolkit2 환경**을 활성화하고 실행합니다. 기존 환경이 없다면 Ubuntu 22.04 x86-64에서 Python 3.10 가상 환경에 `rknn-toolkit2==2.3.2`, `onnx==1.17.0`, `setuptools<81`을 설치하는 구성을 시작점으로 사용합니다. `curl`이 필요합니다.

```bash
cd mec_b5760_xvf3800_stt
python prepare_whisper.py "$PWD/Whisper-Base-RK3576" --convert-rk3576
```

변환한 폴더를 보드의 `~/nfs/Whisper-Base-RK3576`으로 복사합니다. RKNN 실행에 필요한 파일은 두 `.rknn`, `mel_80_filters.txt`, `vocab_zh.txt`입니다. 두 `.onnx`를 같이 복사하면 GUI에서 **Whisper Base · CPU ONNX (진단)**도 사용할 수 있습니다. `--convert-rk3576`을 빼면 ONNX와 부가 파일만 내려받습니다. RKNN 모델 파일은 Git 저장소와 별도로 준비합니다. CPU 진단용 ONNX는 위 다운로드 스크립트로 준비합니다. SenseVoice 모델의 재변환이 필요한 경우 [기존 모델 준비 절차](docs/SENSEVOICE_ORIGINAL.md)를 참고합니다.

## 3. 녹음과 인식

1. 기존 앱이 마이크를 쓰고 있으면 입력을 중지합니다. 새 앱에서 **Recording device**가 XVF3800인지 확인합니다. 기존 보드에서 확인된 장치 설정은 `plughw:CARD=Array,DEV=0`입니다.
2. 입력은 2채널이고 코드 기본 선택은 채널 `1`입니다. 왼쪽 채널을 시험하려면 `bash run.sh --channel 0`으로 실행합니다. 왼쪽은 처리된 음성 경로로 문서화되어 있습니다. 오른쪽은 펌웨어와 설정에 따라 ASR 출력이나 무음일 수 있습니다. 짧은 문장을 녹음해 ch0과 ch1을 각각 들어본 뒤 사용할 채널을 고정합니다. 6채널 펌웨어를 사용하면 캡처 채널 수를 6으로 설정합니다.
3. **STT 엔진**에서 모델을 선택하고 언어 `ko`, 문장 종료 무음 `600 ms`로 시작합니다. **마이크 STT 시작**을 누르고 발화 후 잠시 조용히 기다립니다. 파일 인식은 마이크 입력을 멈추고 **파일 STT**를 누릅니다.
4. 녹음은 `data/recordings`, 엔진 이름이 붙은 결과는 `data/transcripts`, 오류와 처리 시간은 `data/logs`에 저장합니다. DOA 오류가 있으면 USB 접근 권한을 점검할 수 있습니다. ALSA 녹음과 STT는 계속 사용할 수 있습니다.

## 4. 같은 녹음으로 성능 비교

발화별 0.5~8초, 16 kHz / 16-bit / mono WAV를 저장합니다. 녹음 채널과 마이크 위치를 고정하고 한 번 녹음한 WAV를 두 모델에 공통으로 사용합니다. `corpus_example.tsv`를 복사해 실제 파일과 정답을 넣습니다. 헤더는 `wav<TAB>reference`이고 WAV 경로는 TSV 기준 상대 경로 또는 절대 경로입니다. 배경 소음/무발화 클립의 정답은 비워 두세요.

```bash
cd ~/nfs/mec_b5760_xvf3800_stt
.venv/bin/python benchmark.py corpus.tsv --out data/benchmark.json
```

측정은 모델별로 초기화 시간을 별도 기록하고, 워밍업 후 같은 발화를 3회씩 처리합니다. JSON에 발화별 원문·인식문·PCM SHA256, 문자 오류율(CER), 정확 일치 수, 처리 시간 중앙값/p95, 오디오 길이 대비 처리 시간(RTF), 무발화 오인식 수가 저장됩니다. CER은 공백과 문장부호를 제거하고 숫자와 한글/영문 문자를 유지합니다. 숫자 표기가 중요한 명령은 `450`과 `사백오십` 중 어떤 표현을 제품에서 요구할지 정답을 작성할 때 고정합니다. ITN은 비교 시 끕니다.

실사용에서 자주 말하는 센서·카메라 명령, 숫자·단위, 영문 모델명, 소음 조건을 포함해 30~50문장 이상을 비교합니다. **한국어 CER과 핵심 명령·숫자 정확도를 먼저 보고, 차이가 작으면 p95 처리 시간과 무발화 오인식 수를 비교**합니다. 벤치마크의 처리 시간에는 음성이 들어온 뒤 기다리는 600 ms VAD 종료 시간이 포함되지 않습니다. 마지막 후보는 실시간 GUI에서 별도로 확인합니다. CPU 비교를 추가하려면 `--backend sensevoice-rknn --backend whisper-rknn --backend whisper-onnx-cpu`를 붙입니다.

## 검증 범위

Rockchip 공개 ONNX의 한국어 WAV 인식과 x86 RKNN-Toolkit2 2.3.2의 RK3576 encoder/decoder 내보내기를 확인했습니다. Whisper decoder 변환 중 `Unkown op target: 0` 메시지가 있었으나 변환이 완료됐습니다. MEC-B5760에서 실제 RKNN 초기화, WAV 추론, 마이크 성능 측정이 필요합니다. DX-COM 2.5.0의 Whisper encoder/decoder 변환은 시험 환경의 작업 디스크 용량 검사에서 멈췄습니다. DX-M1 실행 성능은 아직 측정되지 않았습니다.

## 참고 자료

- [Rockchip Whisper 예제 및 모델](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/whisper)
- [SenseVoiceSmall RKNN 원본 변환 코드와 모델 카드](https://huggingface.co/ThomasTheMaker/SenseVoiceSmall-RKNN2)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Seeed XVF3800 USB 마이크 안내](https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/)
- [USB 오디오 출력 채널 기본값](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY/tree/master/host_control)
