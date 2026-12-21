MIC-B5760 / RK3576 + DEEPX DX-M1: IP 카메라 2채널 안전모 데모

1. 대상 모델
사용자가 DX-COM 2.5.0으로 변환한 models/helmet_yolo11n.dxnn을 사용합니다.
모델 파일은 Git 저장소와 별도로 준비합니다.
기본 입력: uint8 NHWC [1,640,640,3], RGB. /255 및 CHW 변환은 NPU에 통합되어 있습니다.
지원 출력은 decoded xywh 4개와 클래스 확률 10개 또는 11개를 합친 텐서입니다.
[1,14,N], [1,N,14], [1,15,N], [1,N,15] 레이아웃을 처리합니다.
검증한 클래스는 0 Hardhat(착용), 2 NO-Hardhat(미착용)입니다. 다른 클래스는 ID로 표시합니다.
하드웨어 PPU, raw DFL 다중 출력, 2클래스 YOLOv8 best.pt는 지원 범위 밖입니다.

2. 모델 준비
Git 저장소 루트에서 다음을 실행합니다.
cd helmet_demo/helmet_ipcam_dxm1
mkdir -p models
cp ../models/helmet_yolo11n.dxnn models/

다른 폴더라면 모델을 직접 복사하거나 cameras.json의 model 경로를 절대경로로 설정하세요.
보드 모델 SHA-256: 66395d0082b756cca8715f98d57b991bf522c6b1988e2aece9819d9ab4395be0

3. 실행환경
DX-M1 드라이버 및 DX-RT Python 바인딩(dx_engine)이 이미 설치된 환경이 필요합니다.
DX-COM 컴파일러는 보드에 설치할 필요가 없습니다.
기존 동작하는 DX-M1 데모의 Python을 사용하세요. pip로 이름이 비슷한 dx_engine을 설치하지 마세요.
Ubuntu 시스템 Python의 OpenCV를 사용하는 경우:
sudo apt update
sudo apt install -y python3-opencv python3-numpy ffmpeg

자동 탐색은 ~/nfs/dx-all-suite/dx-runtime/venv-dx-runtime 및 dx_stream 환경 등을 확인합니다.
특정 Python 지정:
HELMET_PYTHON=/실제/가상환경/bin/python bash run_helmet_dual_ipcam.sh --check-model
cv2 import가 실패하면 해당 가상환경의 OpenCV 설치를 확인하세요.
OpenCV에는 GUI(HighGUI) 및 FFmpeg 기능이 필요합니다. headless 패키지는 화면 표시에 부적합합니다.
CAP_PROP_OPEN_TIMEOUT_MSEC/READ_TIMEOUT_MSEC가 있는 FFmpeg 기반 OpenCV가 필요합니다.
DXNN을 로딩하지 못하면 로그의 DX-RT/컴파일러 호환성 오류를 확인하세요.

4. RTSP 주소 입력
cp -n cameras.example.json cameras.json
chmod 600 cameras.json
환경변수 HELMET_CAM1_URL과 HELMET_CAM2_URL에 실제 RTSP 주소를 설정합니다.
또는 cameras.json의 cameras 배열을 편집합니다.
주소 형식은 카메라 제조사별로 다르므로 기존 카메라 웹 화면/설정에서 확인하세요.
예시 형식: rtsp://사용자:비밀번호@카메라IP:554/스트림경로
비밀번호에 @ : / # 등이 있으면 URL 인코딩이 필요할 수 있습니다.
설정 파일에는 인증정보가 포함될 수 있으므로 chmod 600 cameras.json 권장.
환경변수 대입도 지원: "${HELMET_CAM1_URL}", "${HELMET_CAM2_URL}".
프로그램은 설정 파일의 URL을 로그로 출력하지 않으며 OpenCV URL 로그를 억제합니다.
서드파티 네이티브 라이브러리의 오류 메시지에 인증정보가 있을 가능성은 있으므로 로그 공유 전 확인하세요.

5. 먼저 모델만 검사
bash run_helmet_dual_ipcam.sh --check-model
입출력 텐서와 0 입력 1회 추론 결과 구조를 확인합니다. 정확도 검사가 아닙니다.
모델 로딩 또는 출력 구조가 다르면 이 단계에서 중지합니다.

6. 2채널 실행 (보드의 바탕화면 터미널에서)
bash run_helmet_dual_ipcam.sh
Q 또는 ESC: 종료 / F: 전체화면 전환 / 창 닫기 또는 Ctrl+C: 종료.
좌측 CAM1, 우측 CAM2. 초록색: Hardhat(착용), 빨간색: NO-Hardhat(미착용).
기본 classes [0,2]로 안전모 관련 결과만 표시합니다.
각 화면의 수량은 현재 프레임의 검출 박스 수이며 누적 인원/고유 작업자 수가 아닙니다.
confidence: 신뢰도, iou: 클래스별 NMS 기준.
AI FPS: 카메라별 추론 결과 갱신율, ms: 동기 engine.run 시간.
age: 프레임을 보드가 수신한 이후 경과시간. 카메라 내부 인코딩/네트워크 지연은 포함하지 못합니다.

7. 동작 구조와 부하
카메라별 수신 스레드 2개, 최신 프레임 1개씩만 보관합니다.
공통 추론 스레드 1개가 두 카메라를 번갈아 처리합니다. DX-M1 엔진에 동시에 run하지 않습니다.
화면에는 추론한 프레임과 해당 박스를 함께 표시하여 박스가 다른 프레임에 붙지 않도록 합니다.
한 카메라 연결 실패시 다른 카메라는 계속 처리하고 실패한 카메라는 2초 간격 재접속합니다.
마지막 프레임은 STALE 및 경과시간 표시 후 어둡게 처리합니다. 추론 자체 오류는 전체 종료합니다.
성능 부족시 카메라 H.264 서브스트림 640x360 또는 1280x720, 10~15 FPS부터 권장합니다.
OpenCV/FFmpeg CPU 디코딩 기반이며 Rockchip RGA/MPP 하드웨어 디코딩을 사용하는 코드는 아닙니다.
기본 resize_mode는 보정 설정에 맞춘 stretch입니다. letterbox 선택도 가능하지만,
정확도 비교 시 calibration과 실제 추론 전처리를 동일하게 맞춰 재컴파일하는 것이 좋습니다.
모델 미검출은 자동으로 미착용으로 판정하지 않습니다. 턱끈/올바른 착용 여부는 이 모델 대상이 아닙니다.

8. 로그
logs/helmet_날짜_시간.log에 모델 입출력 정보/실제 출력 shape/오류가 저장됩니다.
문제 발생시 --check-model 로그와 2채널 실행 로그를 확인하세요.

검증 범위
Python 문법 및 합성 데이터로 후처리/좌표변환/NMS/화면 구성/공유 추론 루프를 검증했습니다.
MIC-B5760, 실제 DXNN, 실제 두 IP 카메라에서 실행 검증은 아직 수행하지 못했습니다.

참고 공식 API
https://developer.deepx.ai/tech-docs/2.3.3/DXNN-SDK/DX-RT/10_02_Python_API_Reference/
모델 출처
https://huggingface.co/yihong1120/Construction-Hazard-Detection
원본 모델 AGPL-3.0 조건은 변환 후에도 확인하세요.
