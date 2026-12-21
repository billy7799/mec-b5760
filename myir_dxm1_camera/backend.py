"""Use the target's installed DX-APP Python processors and DEEPX dx_engine."""
import os
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from core import align_face, unit

MODEL_FILES = {'object':'yolov5-s_640x640.dxnn','face':'scrfd-500m_640x640.dxnn',
               'recognition':'arcface_iresnet50_112x112_ms1m.dxnn'}

def find_sdk(explicit=None):
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = [Path(os.environ['DX_SUITE']).expanduser()] if os.environ.get('DX_SUITE') else []
        candidates += [Path.home()/'nfs/dx-all-suite',Path('/home/myir/nfs/dx-all-suite'),
            Path('/root/nfs/dx-all-suite'),Path('/root/dx-all-suite'),Path.home()/'deepx/dx-all-suite']
    for p in candidates:
        if (p/'dx-runtime/dx_app/src/python_example/common').is_dir(): return p.resolve()
    raise FileNotFoundError('dx-all-suite를 찾지 못했습니다. --sdk /실제/dx-all-suite 를 지정하세요.')

def find_models(sdk,overrides):
    result = {}
    roots = [sdk/'workspace/res/models',sdk/'dx-runtime/dx_app/assets/models']
    for role,filename in MODEL_FILES.items():
        if overrides.get(role):
            p = Path(overrides[role]).expanduser()
            if not p.is_file(): raise FileNotFoundError(str(p))
            result[role] = p.resolve(); continue
        matches = []
        for root in roots:
            if root.exists(): matches.extend(root.rglob(filename))
        if not matches:
            raise FileNotFoundError(f'{filename} 없음. bash download_models.sh "{sdk}" 실행 또는 --{role}-model 지정')
        result[role] = sorted(matches,key=lambda p:('models-2_5_0' not in str(p),str(p)))[0].resolve()
    return result

def camera_candidates(explicit=None):
    if explicit is not None:
        s = str(explicit)
        return ['/dev/video'+s if s.isdigit() else s]
    found = []
    for dev in sorted(Path('/sys/class/video4linux').glob('video*'),key=lambda p:int(p.name[5:])):
        try:
            node = (dev/'device').resolve()
            for parent in (node,*node.parents):
                if (parent/'idVendor').is_file() and (parent/'idProduct').is_file():
                    if (parent/'idVendor').read_text().strip()=='1bcf' and (parent/'idProduct').read_text().strip()=='2ccb':
                        found.append('/dev/'+dev.name)
                    break
        except OSError: continue
    if not found: raise RuntimeError('USB 카메라 1bcf:2ccb를 찾지 못했습니다. --camera /dev/videoN 으로 직접 지정하세요.')
    return found

def open_camera(explicit,width,height,fps):
    errors = []
    for path in camera_candidates(explicit):
        # Metadata nodes are rejected by actual stream/frame verification.
        cap = cv2.VideoCapture(path,cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
        cap.set(cv2.CAP_PROP_FPS,fps); cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        ok,frame = cap.read() if cap.isOpened() else (False,None)
        if ok and frame is not None:
            print(f'[CAMERA] {path}: {frame.shape[1]}x{frame.shape[0]}, FPS={cap.get(cv2.CAP_PROP_FPS):.1f}',flush=True)
            return cap,frame,path
        cap.release(); errors.append(path)
    raise RuntimeError('카메라 영상을 읽지 못했습니다: '+', '.join(errors)+'; v4l2-ctl --list-formats-ext 로 지원 형식을 확인하세요.')

class DXModel:
    def __init__(self,path,preprocessor,postprocessor,expected_size):
        from dx_engine import InferenceEngine
        self.engine = InferenceEngine(str(path))
        info = self.engine.get_input_tensors_info()
        if len(info)!=1: raise RuntimeError('단일 영상 입력 모델만 지원합니다.')
        self.shape = tuple(info[0]['shape'])
        self.dtype = np.dtype(info[0].get('dtype',np.uint8))
        if len(self.shape)!=4 or self.shape[0]!=1: raise RuntimeError(f'지원하지 않는 입력: {self.shape}')
        self.nchw = self.shape[1]==3
        height,width = self.shape[2:] if self.nchw else self.shape[1:3]
        if (width,height)!=expected_size or (not self.nchw and self.shape[-1]!=3):
            raise RuntimeError(f'모델 입력 크기 불일치: {self.shape}, expected {expected_size}')
        # These official 2_5_0 DXNNs embed normalization and use RGB uint8.
        # Reject other exports rather than silently guessing ArcFace normalization.
        if self.dtype!=np.dtype('uint8'): raise RuntimeError(f'RGB uint8 DXNN 필요: {self.dtype}')
        self.pre = preprocessor; self.post = postprocessor
        print(f'[MODEL] {path} input={self.shape} {self.dtype}',flush=True)
    def run(self,image):
        tensor,context = self.pre.process(image)
        if self.nchw: tensor = tensor.transpose(2,0,1)
        tensor = np.ascontiguousarray(tensor,dtype=self.dtype)
        outputs = list(self.engine.run([tensor]))
        return self.post.process(outputs,context)

class Pipeline:
    def __init__(self,sdk,models,score=.35,face_score=.5,max_faces=5):
        examples = sdk/'dx-runtime/dx_app/src/python_example'
        sys.path.insert(0,str(examples))
        from common.processors.letterbox_preprocessor import LetterboxPreprocessor
        from common.processors.simple_resize_preprocessor import SimpleResizePreprocessor
        from common.processors.yolo_postprocessor import YOLOv5Postprocessor
        from common.processors.face_postprocessor import SCRFDPostprocessor
        from common.processors.arcface_postprocessor import ArcFacePostprocessor
        self.objects = DXModel(models['object'],LetterboxPreprocessor(640,640),
            YOLOv5Postprocessor(640,640,{'conf_threshold':score,'score_threshold':score,'obj_threshold':score,'nms_threshold':.45}),(640,640))
        self.faces = DXModel(models['face'],LetterboxPreprocessor(640,640),
            SCRFDPostprocessor(640,640,{'score_threshold':face_score,'nms_threshold':.4}),(640,640))
        self.rec = DXModel(models['recognition'],SimpleResizePreprocessor(112,112),ArcFacePostprocessor(),(112,112))
        self.max_faces = max_faces
    def process(self,frame):
        objects = self.objects.run(frame)
        people = [d for d in objects if d.class_id==0]
        # Face pass is gated by person detections, then associated by face center.
        faces = self.faces.run(frame) if people else []
        associated = []
        for f in faces:
            x1,y1,x2,y2 = f.box; cx,cy = (x1+x2)/2,(y1+y2)/2
            if any(p.box[0]<=cx<=p.box[2] and p.box[1]<=cy<=p.box[3] for p in people): associated.append(f)
        recognized = []
        for f in sorted(associated,key=lambda f:f.confidence,reverse=True)[:self.max_faces]:
            x1,y1,x2,y2 = f.box
            if min(x2-x1,y2-y1)<60: continue
            points = np.array([[p.x,p.y] for p in f.keypoints],np.float32)
            try: aligned = align_face(frame,points)
            except ValueError: continue
            if cv2.Laplacian(cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()<25: continue
            embedding = self.rec.run(aligned)
            if len(embedding)!=1: raise RuntimeError('ArcFace 출력 개수 오류')
            recognized.append({'box':list(f.box),'crop':aligned,'embedding':unit(embedding[0].embedding)})
        return {'objects':objects,'people':len(people),'face_count':len(faces),
                'associated':associated,'recognized':recognized}
