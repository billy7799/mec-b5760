"""Checked RK3576 RKNN encoder; frontend is supplied by the user's model package."""
import hashlib
import importlib.util
import json
import logging
import re
import time
from pathlib import Path
import numpy as np
from core import decode_ctc

log = logging.getLogger(__name__)

def verify_model(directory):
    root = Path(directory).expanduser().resolve()
    manifest=root/'model_config.json'
    if manifest.is_file():
        cfg=json.loads(manifest.read_text())
        if cfg.get('target_platform') != 'rk3576':
            raise ValueError('RK3576용 변환 모델이 필요합니다. RK3588 모델은 사용할 수 없습니다.')
        signature = (cfg.get('input_frames'), cfg.get('output_layout'), cfg.get('frontend', 'legacy'))
        if signature not in {(171, 'NVT', 'legacy'), (172, 'NTV', 't172')}:
            raise ValueError(f'지원하지 않는 SenseVoice 모델 구성: {signature}')
    else:
        # Legacy upstream packages do not contain our optional conversion metadata.
        # Absence is not evidence of a wrong target. Let RKNN validate load/init,
        # then validate inference output shape/finiteness on the first utterance.
        cfg=dict(target_platform='unverified',input_frames=171,output_layout='NVT')
        log.warning('model_config.json 없음: 기존 모델 검사 모드. target은 미확인; RKNN load/init 및 실제 추론 결과로 검사합니다.')
    names = ['sense-voice-encoder.rknn', 'embedding.npy',
             'chn_jpn_yue_eng_ko_spectok.bpe.model', 'am.mvn']
    if cfg.get('frontend') != 't172':
        names.append('sensevoice_rknn.py')
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError('모델 파일 누락: ' + ', '.join(missing))
    digest=hashlib.sha256()
    with (root/'sense-voice-encoder.rknn').open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    actual=digest.hexdigest()
    if manifest.is_file() and cfg.get('sha256') != actual:
        raise ValueError('RKNN SHA256 불일치: 모델과 model_config.json을 함께 복사하세요.')
    cfg['sha256']=actual
    return root, cfg

class T172Frontend:
    languages = {'auto': 0, 'zh': 3, 'en': 4, 'yue': 7, 'ja': 11, 'ko': 12}

    def __init__(self, cmvn_path):
        import kaldi_native_fbank as knf

        vectors = [np.fromstring(part, sep=' ', dtype=np.float32)
                   for part in re.findall(r'\[([^\]]+)\]', cmvn_path.read_text())]
        self.offset, self.scale = [vector for vector in vectors if vector.size == 560]
        self.knf = knf
        self.options = knf.FbankOptions()
        self.options.frame_opts.samp_freq = 16000
        self.options.frame_opts.dither = 0.0
        self.options.frame_opts.window_type = 'hamming'
        self.options.frame_opts.snip_edges = True
        self.options.mel_opts.num_bins = 80

    def get_features(self, audio):
        fbank = self.knf.OnlineFbank(self.options)
        fbank.accept_waveform(16000, (audio * 32768).tolist())
        fbank.input_finished()
        frames = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        starts = np.arange(0, len(frames), 6)
        indices = np.clip(starts[:, None] + np.arange(-3, 4), 0, len(frames) - 1)
        lfr = frames[indices].reshape(-1, 560)
        return (lfr + self.offset) * self.scale


class Engine:
    def __init__(self, directory):
        root, self.config = verify_model(directory)
        from rknnlite.api import RKNNLite
        import sentencepiece as spm
        self.t172 = self.config.get('frontend') == 't172'
        self.frames = self.config['input_frames']
        if self.t172:
            self.front = T172Frontend(root / 'am.mvn')
            self.languages = self.front.languages
            self.scale = 1.0
        else:
            spec=importlib.util.spec_from_file_location('myir_sensevoice_frontend',root/'sensevoice_rknn.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            frames=getattr(module,'RKNN_INPUT_LEN',171)
            if frames != 171:
                raise ValueError(f'기존 frontend RKNN_INPUT_LEN={frames}; 현재 앱의 171-frame 계약과 다릅니다.')
            self.front=module.WavFrontend(str(root/'am.mvn'))
            self.languages=module.languages
            self.scale=float(getattr(module,'SPEECH_SCALE',0.5))
        self.embedding=np.load(root/'embedding.npy',allow_pickle=False)
        self.sp=spm.SentencePieceProcessor(model_file=str(root/'chn_jpn_yue_eng_ko_spectok.bpe.model'))
        self.encoder=RKNNLite(verbose=False)
        try:
            rc=self.encoder.load_rknn(str(root/'sense-voice-encoder.rknn'))
            if rc != 0: raise RuntimeError(f'RKNN load_rknn failed: {rc}')
            rc=self.encoder.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
            if rc != 0: raise RuntimeError(f'RKNN init_runtime failed: {rc}')
        except Exception:
            self.encoder.release()
            raise
        log.info('NPU init OK declared_target=%s core=AUTO model_sha256=%s scale=%s; first inference pending',self.config['target_platform'],self.config['sha256'],self.scale)
    def transcribe(self, audio, language='ko', itn=False):
        if language not in self.languages: raise ValueError(f'Unsupported language: {language}')
        wave=np.asarray(audio,dtype=np.float32)
        if wave.ndim != 1 or not np.isfinite(wave).all(): raise ValueError('Invalid mono waveform')
        if len(wave) < 1600: return ''
        wave=wave-wave.mean()
        feats=self.front.get_features(wave)
        if feats.ndim != 2 or feats.shape[1] != 560 or not np.isfinite(feats).all():
            raise ValueError(f'Invalid frontend features: {feats.shape}')
        texts=[]
        # Four frames are reserved for language, event, speech and normalization.
        span = self.frames - 4
        for start in range(0,len(feats),span):
            speech=feats[start:start+span]*self.scale
            prefix=self.embedding[np.array([self.languages[language],1,2,14 if itn else 15])]
            data=np.concatenate([prefix,speech],axis=0).astype(np.float32)
            valid=len(data)
            batch=np.zeros((1,self.frames,560),dtype=np.float32)
            batch[0,:valid]=data
            t=time.monotonic()
            outputs=self.encoder.inference(inputs=[batch])
            if outputs is None or len(outputs)!=1: raise RuntimeError('RKNN inference returned no/invalid output')
            logits = outputs[0]
            if self.t172:
                if logits.ndim != 3 or logits.shape[:2] != (1, self.frames):
                    raise ValueError(f'Unexpected T172 SenseVoice output: {logits.shape}')
                logits = logits[:, 4:, :].transpose(0, 2, 1)
                valid -= 4
            ids=decode_ctc(logits,valid,self.sp.get_piece_size())
            text=self.sp.decode(ids)
            texts.append(re.sub(r'<\|[^|]+\|>','',text).strip())
            log.info('NPU inference frames=%d elapsed=%.3fs',valid,time.monotonic()-t)
        return ' '.join(' '.join(texts).split())
    def close(self):
        if self.encoder is not None:
            self.encoder.release()
            self.encoder=None
