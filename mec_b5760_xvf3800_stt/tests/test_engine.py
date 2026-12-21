import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from engine import Engine

class FakeNPU:
    NPU_CORE_AUTO=0
    fail=''
    instances=[]
    def __init__(self,verbose=False): self.released=False; self.inputs=[]; self.instances.append(self)
    def load_rknn(self,path): return -1 if self.fail=='load' else 0
    def init_runtime(self,core_mask): return -2 if self.fail=='init' else 0
    def inference(self,inputs):
        self.inputs.append(inputs[0].copy())
        out=np.zeros((1,4,171),dtype=np.float32); out[:,1,:]=1
        return [out]
    def release(self): self.released=True
class FakeTokenizer:
    def __init__(self,**kwargs): pass
    def get_piece_size(self): return 4
    def decode(self,ids): return ''.join({1:'A',2:'B',3:'C'}[i] for i in ids)

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        (self.root/'sensevoice_rknn.py').write_text('import numpy as np\nSPEECH_SCALE=0.5\nlanguages={"ko":4}\nclass WavFrontend:\n def __init__(self,p): pass\n def get_features(self,a): return np.ones((200,560),np.float32)\n')
        (self.root/'sense-voice-encoder.rknn').write_bytes(b'FAKE')
        np.save(self.root/'embedding.npy',np.ones((20,560),np.float32))
        for n in ['am.mvn','chn_jpn_yue_eng_ko_spectok.bpe.model']: (self.root/n).touch()
        (self.root/'model_config.json').write_text(json.dumps(dict(target_platform='rk3576',input_frames=171,output_layout='NVT',sha256=hashlib.sha256(b'FAKE').hexdigest())))
        self.modules={'rknnlite':types.ModuleType('rknnlite'),'rknnlite.api':types.SimpleNamespace(RKNNLite=FakeNPU),
                      'sentencepiece':types.SimpleNamespace(SentencePieceProcessor=FakeTokenizer)}
        FakeNPU.fail=''; FakeNPU.instances=[]
    def tearDown(self): self.tmp.cleanup()
    def test_long_features_split_into_valid_static_npu_windows(self):
        with patch.dict(sys.modules,self.modules):
            e=Engine(self.root)
            self.assertEqual(e.transcribe(np.ones(32000,np.float32),'ko'), 'A A')
            inputs=FakeNPU.instances[-1].inputs
            self.assertEqual(len(inputs),2)
            self.assertEqual(inputs[0].shape,(1,171,560))
            self.assertTrue((inputs[1][0,37:]==0).all())
            e.close(); self.assertTrue(FakeNPU.instances[-1].released)
    def test_failed_load_and_init_are_fatal_and_release_npu(self):
        for failure in ['load','init']:
            FakeNPU.fail=failure
            with self.subTest(failure=failure),patch.dict(sys.modules,self.modules):
                with self.assertRaisesRegex(RuntimeError,'failed'): Engine(self.root)
                self.assertTrue(FakeNPU.instances[-1].released)
    def test_legacy_assets_without_manifest_reach_real_runtime_checks(self):
        (self.root/'model_config.json').unlink()
        FakeNPU.fail='init'
        with patch.dict(sys.modules,self.modules):
            with self.assertRaisesRegex(RuntimeError,'init_runtime failed'): Engine(self.root)
            self.assertTrue(FakeNPU.instances[-1].released)
    def test_legacy_assets_without_manifest_can_infer_if_runtime_accepts_model(self):
        (self.root/'model_config.json').unlink()
        with patch.dict(sys.modules,self.modules):
            e=Engine(self.root)
            try:
                self.assertEqual(e.transcribe(np.ones(32000,np.float32),'ko'),'A A')
                self.assertEqual(e.config['target_platform'],'unverified')
            finally: e.close()
    def test_wrong_sha_is_rejected_before_loading_npu(self):
        (self.root/'sense-voice-encoder.rknn').write_bytes(b'CHANGED')
        with self.assertRaisesRegex(ValueError,'SHA256'): Engine(self.root)
if __name__=='__main__': unittest.main()
