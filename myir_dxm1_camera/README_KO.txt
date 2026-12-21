MYIR MYC-LR3576 / Ubuntu 22.04 / DEEPX DX-M1 USB 카메라 데모
================================================================

1. 기능
- USB Sunplus 1bcf:2ccb 자동 검색. /dev/video 번호 변경 대응.
- 기본 MJPG 1280x720 30fps 요청. 실제 협상 해상도/FPS는 터미널 출력 확인.
- DX-M1 YOLOv5-s: COCO 80종 사람/사물 검출.
- 사람이 검출되면 DX-M1 SCRFD 실행, 사람 영역 안의 얼굴을 5점 정렬.
- DX-M1 ArcFace IResNet-50 (MS1M)으로 등록 이름 식별. 미등록은 Unknown.
- 메인 창 오른쪽: 얼굴 미리보기, 이름 입력, 현재 얼굴 등록, 등록 목록,
  선택 삭제, 식별 임계값 조절. 여러 사람이면 등록 비활성화.
- 시작/정지, 전체화면/Esc, 종료. GUI 메인 스레드, 카메라 프로세스, 추론 스레드 분리.
  V4L2가 멈추어도 정지 시 카메라 프로세스를 제한 시간 내 종료합니다.
- CPU: V4L2/MJPEG 디코딩, 정렬/리사이즈, SDK 후처리, GUI.
  AI 추론은 DX-M1에서 수행. CPU AI 대체 경로 없음. RGA 불필요.

2. 설치
Git 저장소 루트에서:

  cd myir_dxm1_camera
  bash install.sh /home/myir/nfs/dx-all-suite
  bash download_models.sh
  bash run.sh --check
  bash run.sh

root 계정에서 SDK가 /root/nfs/dx-all-suite인 경우:

  bash install.sh /root/nfs/dx-all-suite
  bash download_models.sh
  bash run.sh --check
  bash run.sh

보드에 설치된 DX SDK의 실제 경로를 넘기세요. 설치에는 sudo 권한과 인터넷 연결이 필요합니다.
기존 DX runtime 패키지/모델/드라이버는 업그레이드하지 않습니다.
카메라 앱 .venv 안에만 numpy 1.26.4 / opencv-python-headless 4.8.1.78 /
Pillow 10.4.0을 설치합니다. Tk GUI이므로 OpenCV HighGUI/Qt는 필요 없습니다.
기존 모델은 재다운로드하지 않고, 없는 파일만 받습니다.
앱의 .venv는 별도이며 설치된 DX runtime의 site-packages를 참조합니다.
DX_PYTHON=/정상동작하는/venv/bin/python bash install.sh /SDK경로
형식으로 기존 DX Python을 지정할 수 있습니다. Python 3.10 기준입니다.

GUI는 보드의 그래픽 데스크톱 터미널에서 실행하세요. SSH root 셸만으로는
DISPLAY/XAUTHORITY 접근이 없어 창이 열리지 않을 수 있습니다.
가급적 GUI 로그인 사용자로 설치하고 실행하세요.

3. 등록 방법
- 시작을 누르고 모델/카메라 초기화를 기다립니다.
- 한 사람만 화면에 들어오도록 하고 정면 얼굴을 크게 보여 줍니다.
- 오른쪽에 얼굴 미리보기와 '현재 얼굴을 등록할 수 있습니다' 표시를 확인합니다.
- 등록 이름 입력 후 '현재 얼굴 등록' 클릭 또는 입력란에서 Enter.
- 같은 이름은 갱신 확인창이 열립니다. 삭제도 확인 후 진행됩니다.
- 영상 아래 얼굴 박스에 이름과 cosine 유사도가 표시됩니다.
- 이름은 한글 지원. 한글 입력 자체는 Ubuntu 한글 입력기 설정이 필요합니다.
- 흐림/작은 얼굴(원본 기준 최소 60px)/오래된 프레임은 등록하지 않습니다.
- 임계값 기본 0.45. 오인식이 있으면 높이고, 같은 사람을 Unknown으로
  표시하면 조명/정면/얼굴 크기를 먼저 확인한 후 조절하세요.
- 저장 위치: 앱폴더/data/gallery.json. 이름과 정규화 얼굴 특징만 저장합니다.
  원본 사진/영상은 저장하지 않습니다. 한 이름에 현재 샘플 한 개를 저장합니다.
- ArcFace 모델 SHA256을 저장하여 다른 모델의 특징과 섞이지 않게 합니다.
  모델 변경 시 새 --data-dir를 사용하고 다시 등록하세요.
- 단일 RGB 카메라 데모이며 사진/영상 재생에 대한 생체 감지는 없습니다.

4. 카메라 직접 지정 / 해상도 변경

  v4l2-ctl --list-devices
  v4l2-ctl -d /dev/video0 --list-formats-ext
  bash run.sh --camera /dev/video0
  bash run.sh --width 640 --height 480 --fps 30

자동 검색은 지정 USB VID/PID만 사용합니다. 동일 모델 여러 대 연결 시
첫 번째로 정상 스트리밍되는 노드를 선택하므로 --camera /dev/v4l/by-id/... 를
명시하여 고정하세요. 카메라를 다른 프로그램과 동시에 열지 마세요.

5. 모델
  workspace/res/models/models-2_5_0/yolov5-s_640x640.dxnn
  workspace/res/models/models-2_5_0/scrfd-500m_640x640.dxnn
  workspace/res/models/models-2_5_0/arcface_iresnet50_112x112_ms1m.dxnn

정확도/처리속도 균형을 고려하여 IResNet-50 (MS1M)을 기본으로 선택했습니다.
download_models.sh가 공식 DEEPX modelzoo 2_5_0에서 누락 모델을 받습니다.
다른 위치라면 다음과 같이 각 경로를 지정할 수 있습니다:

  bash run.sh --object-model /path/yolov5-s_640x640.dxnn \
    --face-model /path/scrfd-500m_640x640.dxnn \
    --recognition-model /path/arcface_iresnet50_112x112_ms1m.dxnn

모델 이름 변경만으로 YOLO11 등 다른 구조를 연결하면 안 됩니다.
어댑터는 위 RGB uint8 모델/입력 크기만 지원하며 다른 입력 형식은 오류로
알립니다. DX-APP의 설치된 common 전처리/후처리를 그대로 불러옵니다.
공식 소스 참고(2026-11-10 확인):
https://github.com/DEEPX-AI/dx_app
https://github.com/DEEPX-AI/dx_app/blob/main/scripts/modelzoo_manifest.json
검토한 공식 소스 HEAD: 375de0344f1472806bf8e008655aedaba0faca81
사용자 보드의 SDK 소스 버전에 따라 API 차이가 있으면 로그 확인이 필요합니다.

6. 오류 확인

  ls -l /dev/dxrt*
  lspci
  dxrt-cli -s
  bash run.sh --check 2>&1 | tee check.log
  bash run.sh 2>&1 | tee camera.log

--check는 3개 실제 DX-M1 모델 추론, DB 호환성, 카메라 후보 검색을 수행하며
카메라 스트리밍은 GUI 시작 버튼에서 확인합니다.
/dev/dxrt0 없음: PCIe/드라이버 점검. 권한 오류는 기존 SDK의 장치 권한 규칙 확인.
video 그룹을 새로 추가했으면 로그아웃/로그인 후 실행하세요.
USB2 환경에서는 720p MJPG부터 확인하세요. 입력 FPS=30 요청이 실제 AI FPS를
의미하지 않습니다. 사람 수가 늘면 ArcFace 횟수만큼 AI FPS가 낮아집니다.

7. 검증 범위
- 로컬 단위 테스트: DB 저장/한글/삭제/모델 불일치/무효 특징값/등록 제한/정렬,
  사람 검출에 따른 얼굴 추론 분기와 얼굴-사람 연계 검사.
- 공식 DX-APP common 전처리/후처리에 합성 텐서를 넣어 API 호환 확인.
- 실제 MYC-LR3576, DX-M1, USB 카메라는 이 작성 환경에서 접근할 수 없으므로
  실제 추론 성능/정확도/장치 동작은 보드에서 --check 및 GUI로 확인해야 합니다.

8. 다른 얼굴 식별 모델 비교
기본: IResNet-50 (MS1M). MobileFaceNet 또는 IResNet-100도 동일한
112x112 RGB uint8 입력일 때 --recognition-model 로 지정 가능합니다.
모델 변경 시 --data-dir ./data_mobile 등 별도 DB를 사용하여 다시 등록하세요.

공식 DEEPX Model Zoo 2026-11-10 조회 수치(Q-Lite / LFW Accuracy):
MobileFaceNet 93.7667%, IResNet-50 98.55%, IResNet-100 98.6667%, R50 97.1167%.
정확도는 LFW 평가값이며 실제 카메라의 오인식률/등록 인원별 성능과 다릅니다.
웹페이지/SDK 내 자동 생성 모델 카드 사이에 수치 차이가 있어 현재 웹페이지를
기준으로 정리했습니다. 원문: https://developer.deepx.ai/modelzoo/

Model Zoo는 MIT로 표기하지만 InsightFace 원본은 코드 라이선스와 별도로
사전학습 모델/데이터를 비상업 연구용으로 제한한다고 명시합니다.
상업 데모/제품 적용 조건은 모델 공급처의 해당 가중치 이용조건 확인 필요.
https://github.com/deepinsight/insightface#license

GUI 실표시/실제 하드웨어 검증은 이 작성 환경에서 수행하지 못했습니다.

9. NumPy 2 / OpenCV ABI 오류 수정 (2026-11-10)
증상: _ARRAY_API not found / numpy.core.multiarray failed to import.
기존 설치는 SDK site-packages 전체를 참조하여 NumPy 2가 선택될 수 있었습니다.
수정: 앱 .venv의 site-packages에 호환 wheel 3종을 직접 설치하여 우선 사용하고,
PYTHONPATH/PYTHONHOME/user-site 영향을 차단합니다. 기존 RKNN/DX SDK 환경은 수정하지 않습니다.
이미 설치한 경우 업데이트 ZIP을 ~/nfs 에서 unzip -o 한 다음:
  cd ~/nfs/myir_dxm1_camera
  bash repair_env.sh /home/myir/nfs/dx-all-suite
  bash run.sh --check
  bash run.sh
모델은 다시 다운로드할 필요가 없습니다. data/gallery.json도 유지합니다.
