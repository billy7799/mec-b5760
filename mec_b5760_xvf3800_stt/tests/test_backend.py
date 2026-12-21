import tempfile
import unittest
import wave
from pathlib import Path
from backend import WaveSink
from engine import verify_model

class BackendTests(unittest.TestCase):
    def test_shared_recording_wav_finalizes_header(self):
        with tempfile.TemporaryDirectory() as td:
            sink=WaveSink(); p=Path(td)/'test.wav'
            sink.start(p); sink.write(b'\x01\x00'*960); self.assertEqual(sink.stop(),p)
            sink.write(b'\x02\x00'*480)  # harmless after stop
            with wave.open(str(p),'rb') as w:
                self.assertEqual((w.getframerate(),w.getnchannels(),w.getnframes()),(16000,1,960))
    def test_no_rk3588_model_can_be_mistaken_for_rk3576(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ['sensevoice_rknn.py','sense-voice-encoder.rknn','embedding.npy','chn_jpn_yue_eng_ko_spectok.bpe.model','am.mvn']: (root/name).touch()
            (root/'model_config.json').write_text(json.dumps({'target_platform':'rk3588'}))
            with self.assertRaisesRegex(ValueError,'RK3576'): verify_model(root)
if __name__=='__main__': unittest.main()
