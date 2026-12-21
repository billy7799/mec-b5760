#!/usr/bin/env python3
"""Fetch only frontend/decoder assets and upstream conversion script (no RK3588 RKNN)."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

REPO='ThomasTheMaker/SenseVoiceSmall-RKNN2'
ASSETS=['sensevoice_rknn.py','embedding.npy','chn_jpn_yue_eng_ko_spectok.bpe.model','am.mvn']

def fetch(url,path):
    tmp=path.with_name(path.name+'.part')
    try:
        with urllib.request.urlopen(url,timeout=60) as src,tmp.open('wb') as dst:
            while True:
                buf=src.read(1024*1024)
                if not buf: break
                dst.write(buf)
        tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--with-onnx',action='store_true',help='Also download ~937 MB FP32 encoder for x86 conversion')
    p.add_argument('--revision',default='main',help='Upstream commit/revision; resolved to commit before transfer')
    args=p.parse_args()
    root=args.directory.expanduser().resolve(); root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{args.revision}',timeout=30) as r:
        revision=json.load(r)['sha']
    for name in ASSETS+['convert_rknn.py','README.md']:
        dest=root/name
        if dest.exists():
            raise FileExistsError(f'{dest}: 기존 파일 보호를 위해 새 폴더를 사용하세요.')
    for name in ASSETS+['convert_rknn.py','README.md']:
        print('Downloading',name,flush=True)
        fetch(f'https://huggingface.co/{REPO}/resolve/{revision}/{name}',root/name)
    record=dict(repo=REPO,revision=revision,assets={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ASSETS+['convert_rknn.py']})
    (root/'source_assets.json').write_text(json.dumps(record,indent=2)+'\n')
    if args.with_onnx:
        name='sense-voice-encoder.onnx'
        if (root/name).exists(): raise FileExistsError(str(root/name))
        with urllib.request.urlopen('https://huggingface.co/api/models/lovemefan/SenseVoice-onnx',timeout=30) as r:
            onnx_revision=json.load(r)['sha']
        print('Downloading FP32 ONNX (~937 MB)',flush=True)
        fetch(f'https://huggingface.co/lovemefan/SenseVoice-onnx/resolve/{onnx_revision}/{name}',root/name)
        record['onnx_repo']='lovemefan/SenseVoice-onnx'
        record['onnx_revision']=onnx_revision
        (root/'source_assets.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Assets ready:',root)
    print('다음: upstream과 일치하는 sense-voice-encoder.onnx를 준비하고 convert_rk3576.py 실행')
if __name__=='__main__': main()
