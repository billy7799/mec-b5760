#!/usr/bin/env python3
"""Run the upstream graph conversion with RK3576 target, then write checked manifest.
Run in an x86 Ubuntu RKNN-Toolkit2 environment, NOT the board Lite2 environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime,timezone

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model_dir',type=Path)
    args=p.parse_args(); root=args.model_dir.expanduser().resolve()
    required=['convert_rknn.py','sense-voice-encoder.onnx','sensevoice_rknn.py','embedding.npy','chn_jpn_yue_eng_ko_spectok.bpe.model','am.mvn']
    missing=[n for n in required if not (root/n).is_file()]
    if missing: raise FileNotFoundError(', '.join(missing))
    model=root/'sense-voice-encoder.rknn'
    if model.exists(): raise FileExistsError(f'{model}: 새 변환 폴더를 사용하세요. 기존 모델을 덮어쓰지 않습니다.')
    source=(root/'convert_rknn.py').read_text()
    source,count=re.subn(r"target_platform\s*=\s*(['\"])rk3588\1", "target_platform='rk3576'",source)
    if count!=1 or not re.search(r'speech_length\s*=\s*171\b',source):
        raise RuntimeError('Upstream converter contract changed; target/171-frame conversion must be reviewed.')
    runner=root/'convert_rknn_for_rk3576.py'
    runner.write_text(source)
    subprocess.run([sys.executable,str(runner),'encoder'],cwd=root,check=True)
    if not model.is_file() or model.stat().st_size < 1024: raise RuntimeError('RKNN export failed')
    from importlib.metadata import version
    config=dict(target_platform='rk3576',input_frames=171,feature_dim=560,output_layout='NVT',
                sha256=hashlib.sha256(model.read_bytes()).hexdigest(),toolkit_version=version('rknn-toolkit2'),
                created_utc=datetime.now(timezone.utc).isoformat(),
                source_onnx_sha256=hashlib.sha256((root/'sense-voice-encoder.onnx').read_bytes()).hexdigest())
    (root/'model_config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('RK3576 model exported:',model)
    print('모델과 model_config.json 및 frontend/decoder assets를 MYIR 보드로 함께 복사하세요.')
if __name__=='__main__': main()
