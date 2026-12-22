# MEC-B5760 데모 소스

MYIR RK3576 보드의 `~/nfs`에서 사용한 데모입니다. 수집 환경은 Ubuntu 22.04.5 ARM64, 커널 6.1.118입니다.

| 구성 | 구현 및 실행 안내 |
| --- | --- |
| XVF3800 음성 인식 | [설치 및 사용](mec_b5760_xvf3800_stt/README_KO.md) · XVF3800 녹음, DOA, SenseVoiceSmall 및 Whisper Base 비교, BOXER 연동 |
| DX-M1 USB 카메라 | [설치 및 사용](myir_dxm1_camera/README_KO.txt) · YOLOv5-s 객체 검출, SCRFD 얼굴 검출, ArcFace 등록 및 식별 |
| DX-M1 안전모 데모 | [설치 및 사용](helmet_demo/helmet_ipcam_dxm1/README_KO.txt) · RTSP 카메라 2채널, YOLO11n 안전모 검출 |
| 음성 데모 화면 배치 | [실행 스크립트](run_mec_voice_layout.sh) · Xfce/X11에서 BOXER Voice Studio, STT, 카메라 창 배치 |

## 시작하기

```bash
git clone https://github.com/billy7799/mec-b5760.git
cd mec-b5760
```

### 새 MEC-B5760에서 일괄 설치

Ubuntu 22.04 ARM64의 일반 로그인 계정에서 실행합니다. 필요한 시스템 패키지는 스크립트가 sudo로 설치합니다.

```bash
bash install_mec_b5760.sh
```

기본 설치에서 SenseVoiceSmall RK3576 모델과 USB 카메라용 DXNN 3종을 원본에서 받습니다. RKNNLite2 2.3.2를 앱 가상환경에 설치하고, 보드의 RKNN BSP 라이브러리가 없으면 Rockchip의 2.3.2 사용자 공간 라이브러리를 설치합니다. DX-M1 드라이버와 DX-RT가 없는 경우 고정된 DEEPX SDK 버전으로 설치합니다. RK3576 커널 드라이버는 MYIR BSP에서 제공해야 합니다.

#### Whisper·안전모 모델도 설치

모델이 남아 있는 기존 보드에 SSH로 접근할 수 있으면 다음과 같이 실행합니다.

```bash
bash install_mec_b5760.sh --source-board myir@기존보드주소
```

USB나 로컬에 옮겨 둔 모델로도 설치할 수 있습니다.

```bash
bash install_mec_b5760.sh --assets-dir /경로/모델백업
```

SSH는 해당 계정의 `~/nfs`에서, USB·로컬 백업은 지정한 루트에서 아래 경로의 파일만 읽습니다.

| 위치 | 필요한 파일 |
| --- | --- |
| `Whisper-Base-RK3576/` | `whisper_encoder_base_20s.rknn`, `whisper_decoder_base_20s.rknn`, `mel_80_filters.txt`, `vocab_zh.txt` |
| `helmet_demo/helmet_ipcam_dxm1/models/` | `helmet_yolo11n.dxnn` |
| `SenseVoiceSmall-RK3576/` (선택) | `sense-voice-encoder.rknn`, `am.mvn`, `embedding.npy`, `chn_jpn_yue_eng_ko_spectok.bpe.model` |

Whisper와 안전모 모델은 기존 보드에서 검증한 SHA-256 값과 일치해야 합니다. 새로 변환하거나 다른 모델을 쓸 때는 앱별 문서에 따라 별도의 경로에서 시험하세요. 예제 RTSP 설정은 `cameras.json`이 없을 때 생성됩니다. 실제 카메라 주소는 접속할 보드에서 환경변수 또는 로컬 설정 파일에 입력합니다.

#### 설치 확인

- DX-M1 드라이버를 새로 설치할 때 현재 커널의 헤더가 필요합니다. 기본 패키지 저장소에 없으면 MYIR BSP에서 받은 헤더를 `--kernel-headers-deb /경로/headers.deb`로 전달합니다.
- 설치는 기존 BSP 라이브러리와 DX 런타임을 감지해 재사용합니다. 검증된 DX-M1 조합은 DX-RT 3.5.0, 드라이버 2.7.0, 펌웨어 2.7.6입니다. 펌웨어는 설치 스크립트에서 자동으로 갱신하지 않습니다.
- 설치 마지막에 테스트 입력으로 RKNN과 DX-M1 모델 추론을 검사합니다. 장치 권한이 새 세션에서 적용되면 다시 로그인하고 `bash install_mec_b5760.sh --verify-only`를 실행합니다. Whisper와 안전모까지 검사하려면 `--verify-only --full`을 사용합니다.
- 바탕화면에서 STT·USB 카메라 런처를 열고 실제 마이크와 UVC 영상을 확인합니다. 안전모는 RTSP 주소를 설정한 뒤 `bash helmet_demo/helmet_ipcam_dxm1/run_helmet_dual_ipcam.sh`로 실행합니다.

### 앱별 설정과 수동 설치

앱별 설치 및 모델 준비는 표의 문서를 따릅니다. 기존 보드의 모델 기본 경로는 `~/nfs/SenseVoiceSmall-RK3576`과 `~/nfs/Whisper-Base-RK3576`입니다. DX-M1 앱은 이미 설치된 드라이버와 DX-RT Python 환경을 사용합니다.

- SenseVoiceSmall을 다시 준비하려면 [모델 준비 문서](mec_b5760_xvf3800_stt/docs/SENSEVOICE_ORIGINAL.md)를 참고합니다. 이 문서의 재변환 절차는 171-frame 모델용입니다.
- Whisper Base는 [변환 스크립트](mec_b5760_xvf3800_stt/prepare_whisper.py)로 준비합니다. [보드에서 사용한 모델 버전](Whisper-Base-RK3576/whisper_manifest.json)을 참고할 수 있습니다.
- USB 카메라 DXNN은 [모델 다운로드 스크립트](myir_dxm1_camera/download_models.sh)로 준비합니다.
- 안전모 데모에는 기존 `helmet_yolo11n.dxnn`을 복사하고 `cameras.example.json`을 `cameras.json`으로 복사해 RTSP를 설정합니다. 모델의 출처와 지원 입출력은 데모 사용 문서에 있습니다.
- 음성 데모 배치는 각 앱을 설치한 후 Xfce 데스크톱에서 실행합니다. `MEC_BOXER_VOICE_URL`에는 실제 BOXER Voice Studio 주소를 지정합니다. 대상 브라우저 창이 이미 열려 있으면 스크립트가 기존 창을 사용합니다.

```bash
MEC_BOXER_VOICE_URL='http://boxer-host:7862' bash run_mec_voice_layout.sh
```

## 보드에 함께 있던 외부 프로젝트

| 보드 경로 | 원본 |
| --- | --- |
| `dx-all-suite` | [DEEPX-AI/dx-all-suite @ afa74ad](https://github.com/DEEPX-AI/dx-all-suite/tree/afa74ada3b7718f13503f952032ad895f03760da) |
| `helmet-detection` | [wujixiu/helmet-detection @ 8eff5c5](https://github.com/wujixiu/helmet-detection/tree/8eff5c59ddfba5a29e0b76aeb48babcb49246178) |
| `Helmet-Detection-YoloV5` | [FanDady/Helmet-Detection-YoloV5 @ f451003](https://github.com/FanDady/Helmet-Detection-YoloV5/tree/f451003a1dce4de69c2d48be056248091f547cef) |
| `yolov8n-helmet-detection` | [iam-tsr/yolov8n-helmet-detection](https://huggingface.co/iam-tsr/yolov8n-helmet-detection) |

장치별 SDK, 모델 바이너리 및 라이선스는 원본 공급처 또는 기존 보드에서 준비합니다. 카메라 주소, 얼굴 등록 데이터, 녹음 및 전사는 실행 환경에서 관리합니다.
