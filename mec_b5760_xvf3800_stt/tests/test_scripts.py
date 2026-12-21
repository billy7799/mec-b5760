import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import convert_rk3576

PACKAGE=Path(__file__).resolve().parents[1]

class ScriptTests(unittest.TestCase):
    def test_launcher_install_handles_space_and_percent_in_path(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); app=root/'app path 50%'; app.mkdir(); home=root/'home'; home.mkdir()
            for name in ['run.sh','install_launcher.sh']: shutil.copy(PACKAGE/name,app/name)
            env=dict(os.environ,HOME=str(home),XDG_CONFIG_HOME=str(home/'config'),XDG_DATA_HOME=str(home/'share'))
            p=subprocess.run(['bash',str(app/'install_launcher.sh')],env=env,capture_output=True,text=True,timeout=5)
            self.assertEqual(p.returncode,0,p.stderr)
            menu=home/'share/applications/mec-b5760-xvf3800-stt.desktop'
            self.assertTrue(menu.is_file())
            content=menu.read_text()
            self.assertIn('app path 50%%/run.sh',content)
            self.assertTrue((home/'Desktop/mec-b5760-xvf3800-stt.desktop').is_file())
    def test_conversion_writes_manifest_only_for_successful_target_export(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for n in ['sense-voice-encoder.onnx','sensevoice_rknn.py','embedding.npy','chn_jpn_yue_eng_ko_spectok.bpe.model','am.mvn']: (root/n).touch()
            (root/'convert_rknn.py').write_text("from pathlib import Path\nspeech_length = 171\ntarget_platform='rk3588'\nassert target_platform=='rk3576'\nPath('sense-voice-encoder.rknn').write_bytes(b'FAKE'*1024)\n")
            with patch.object(sys,'argv',['convert_rk3576.py',str(root)]),patch('importlib.metadata.version',return_value='TEST'):
                convert_rk3576.main()
            cfg=json.loads((root/'model_config.json').read_text())
            self.assertEqual(cfg['target_platform'],'rk3576')
            self.assertEqual(cfg['sha256'],hashlib.sha256(b'FAKE'*1024).hexdigest())
