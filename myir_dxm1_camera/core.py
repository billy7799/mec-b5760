"""Gallery persistence, face alignment, and registration policy (no GUI/DX dependency)."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import cv2
import numpy as np

ARCFACE_TEMPLATE = np.array([[38.2946,51.6963],[73.5318,51.5014],
    [56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)

def model_hash(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def unit(vector):
    a = np.asarray(vector,dtype=np.float32).reshape(-1)
    n = np.linalg.norm(a)
    if a.size < 2 or not np.isfinite(a).all() or not np.isfinite(n) or n < 1e-8:
        raise ValueError('유효하지 않은 얼굴 특징값입니다.')
    return a/n

def registration_reason(people, faces, age, valid):
    if people != 1 or faces != 1: return '등록할 사람 한 명만 카메라 앞에 서 주세요.'
    if age > 1.0: return '최신 얼굴 영상을 기다려 주세요.'
    if not valid: return '얼굴을 크게, 정면으로 보여 주세요.'
    return None

def align_face(image, points):
    p = np.asarray(points,dtype=np.float32)
    if p.shape != (5,2) or not np.isfinite(p).all() or np.linalg.norm(p[0]-p[1]) < 5:
        raise ValueError('얼굴의 5개 특징점을 확인할 수 없습니다.')
    # Similarity transform with no reflection: least squares over all five points.
    x = p-p.mean(0); y = ARCFACE_TEMPLATE-ARCFACE_TEMPLATE.mean(0)
    u,s,vt = np.linalg.svd(x.T @ y)
    sign = np.ones(2); sign[-1] = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag(sign) @ vt
    scale = float((s*sign).sum()/(x*x).sum())
    shift = ARCFACE_TEMPLATE.mean(0)-p.mean(0) @ r*scale
    matrix = np.column_stack(((scale*r).T,shift))
    if not np.isfinite(matrix).all() or scale <= 0: raise ValueError('얼굴 정렬 실패')
    return cv2.warpAffine(image,matrix,(112,112),flags=cv2.INTER_LINEAR)

class Gallery:
    def __init__(self,path,model_id):
        self.path = Path(path); self.model_id = model_id; self.entries = {}
        if self.path.exists():
            obj = json.loads(self.path.read_text(encoding='utf-8'))
            if obj.get('version') != 1 or obj.get('model_sha256') != model_id:
                raise ValueError('얼굴 DB와 ArcFace 모델이 다릅니다. 다른 --data-dir를 사용하세요.')
            self.entries = {str(n):unit(v) for n,v in obj['entries'].items()}
            if len({v.size for v in self.entries.values()}) > 1: raise ValueError('얼굴 DB 차원 오류')
    def names(self): return sorted(self.entries)
    def _save(self, entries):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        data = {'version':1,'model_sha256':self.model_id,
                'entries':{k:v.tolist() for k,v in entries.items()}}
        fd,tmp = tempfile.mkstemp(prefix='.gallery-',dir=self.path.parent)
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:
                json.dump(data,f,ensure_ascii=False,allow_nan=False); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        self.entries = entries
    def add(self,name,vector,replace=False):
        name = name.strip()
        if not name or len(name)>64 or any(ord(c)<32 for c in name): raise ValueError('이름은 1~64자로 입력하세요.')
        if name in self.entries and not replace: raise ValueError('이미 등록된 이름입니다.')
        v = unit(vector)
        if self.entries and v.size != next(iter(self.entries.values())).size: raise ValueError('얼굴 특징 차원 오류')
        entries = dict(self.entries); entries[name] = v; self._save(entries)
    def delete(self,name):
        entries = dict(self.entries); entries.pop(name); self._save(entries)
    def match(self,vector,threshold=.45):
        v = unit(vector)
        if not self.entries: return 'Unknown',0.0
        if v.size != next(iter(self.entries.values())).size: raise ValueError('얼굴 특징 차원 오류')
        name,score = max(((n,float(v@e)) for n,e in self.entries.items()),key=lambda x:x[1])
        return (name if score>=threshold else 'Unknown'),score
