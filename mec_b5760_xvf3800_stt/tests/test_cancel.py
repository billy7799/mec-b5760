import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from backend import Inference

class CancelTests(unittest.TestCase):
    def test_file_conversion_stops_promptly_when_app_closes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'input.wav'; src.touch(); marker=root/'started'
            ffmpeg=root/'ffmpeg'
            ffmpeg.write_text('#!'+sys.executable+'\nimport time\nfrom pathlib import Path\nPath('+repr(str(marker))+').touch()\ntime.sleep(3)\n')
            ffmpeg.chmod(0o755)
            worker=Inference(lambda *a:None)
            errors=[]
            def target():
                try: worker.transcribe_file(src,'ko',False)
                except Exception as e: errors.append(e)
            with patch.dict(os.environ,{'PATH':str(root)+os.pathsep+os.environ['PATH']}):
                t=threading.Thread(target=target); t.start()
                deadline=time.monotonic()+2
                while not marker.exists() and time.monotonic()<deadline: time.sleep(.01)
                self.assertTrue(marker.exists())
                worker.stop_event.set(); t.join(1)
                stopped=not t.is_alive()
                t.join(5)
                self.assertTrue(stopped,'ffmpeg must be terminated when closing')
                self.assertEqual(errors,[])
