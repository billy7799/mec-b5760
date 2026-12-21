import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
import wave
from backend import Capture, WaveSink

class CaptureTests(unittest.TestCase):
    def test_fragmented_stereo_stream_records_selected_channel_and_closes_wav(self):
        events=[]
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            fake=root/'arecord'
            fake.write_text('#!'+sys.executable+'\nimport os,sys\na=b"\\x64\\x00\\xc8\\x00"*960\nfor i in range(0,len(a),113): os.write(1,a[i:i+113])\nsys.stderr.write("fake capture ended\\n")\n')
            fake.chmod(0o755)
            sink=WaveSink(); sink.start(root/'test.wav')
            vad=types.SimpleNamespace(Vad=lambda mode:types.SimpleNamespace(is_speech=lambda *a:True))
            with patch.dict(os.environ,{'PATH':str(root)+os.pathsep+os.environ['PATH']}),patch.dict(sys.modules,{'webrtcvad':vad}), self.assertLogs('backend',level='INFO'):
                cap=Capture('plughw:CARD=Array,DEV=0',2,1,sink,threading.Event(),lambda pcm:None,
                            lambda k,v:events.append((k,v)),root/'arecord.log')
                cap.start(); cap.join(5)
                self.assertFalse(cap.is_alive())
            with wave.open(str(root/'test.wav'),'rb') as w:
                self.assertEqual(w.getnframes(),960)
                self.assertEqual(w.readframes(960),b'\xc8\x00'*960)
            self.assertTrue(any(k=='record_saved' for k,v in events))
            self.assertTrue(any(k=='error' and 'EOF' in v for k,v in events))
    def test_disconnect_flushes_buffered_audio_and_last_utterance(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); fake=root/'arecord'
            fake.write_text('#!'+sys.executable+'\nimport os\nos.write(1,b"\\x64\\x00"*5000)\n')
            fake.chmod(0o755)
            sink=WaveSink(); sink.start(root/'test.wav')
            submitted=[]; events=[]; stt=threading.Event(); stt.set()
            vad=types.SimpleNamespace(Vad=lambda mode:types.SimpleNamespace(is_speech=lambda *a:True))
            with patch.dict(os.environ,{'PATH':str(root)+os.pathsep+os.environ['PATH']}),patch.dict(sys.modules,{'webrtcvad':vad}), self.assertLogs('backend',level='INFO'):
                cap=Capture('test',1,0,sink,stt,submitted.append,lambda k,v:events.append((k,v)),root/'err.log')
                cap.start(); cap.join(5)
                self.assertFalse(cap.is_alive())
            with wave.open(str(root/'test.wav'),'rb') as w: self.assertEqual(w.getnframes(),5000)
            self.assertEqual(len(submitted),1)
            self.assertEqual(len(submitted[0]),10000)
            self.assertIn('EOF',events[-1][1])
    def test_stop_unblocks_stalled_capture(self):
        events=[]
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); fake=root/'arecord'
            fake.write_text('#!'+sys.executable+'\nimport time\ntime.sleep(30)\n'); fake.chmod(0o755)
            vad=types.SimpleNamespace(Vad=lambda mode:types.SimpleNamespace(is_speech=lambda *a:False))
            with patch.dict(os.environ,{'PATH':str(root)+os.pathsep+os.environ['PATH']}),patch.dict(sys.modules,{'webrtcvad':vad}), self.assertLogs('backend',level='INFO'):
                cap=Capture('test',2,0,WaveSink(),threading.Event(),lambda pcm:None,lambda k,v:events.append((k,v)),root/'err.log')
                cap.start(); cap.stop(); cap.join(2)
                self.assertFalse(cap.is_alive())
                self.assertEqual(events[-1][0],'capture_done')
if __name__=='__main__': unittest.main()
