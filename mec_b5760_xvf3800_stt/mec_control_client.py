"""Poll BOXER for STT commands without opening a listening port on MEC."""
import hashlib
import hmac
import json
import threading
import time
from urllib.request import Request, ProxyHandler, build_opener

from mec_boxer_sender import CONFIG_PATH


class ControlClient(threading.Thread):
    def __init__(self, emit):
        super().__init__(name='boxer-command-poll', daemon=True)
        self.emit = emit
        self.stop_event = threading.Event()
        self.snapshot = None

    def run(self):
        opener = build_opener(ProxyHandler({}))
        while not self.stop_event.wait(.5):
            snapshot = self.snapshot
            if snapshot is None or not CONFIG_PATH.is_file():
                continue
            try:
                config = json.loads(CONFIG_PATH.read_text())
                body = json.dumps(snapshot).encode()
                stamp = str(int(time.time()))
                mac = hmac.new(bytes.fromhex(config['key']), stamp.encode() + b'\n' + body,
                               hashlib.sha256).hexdigest()
                url = config['url'].rsplit('/', 1)[0] + '/control'
                request = Request(url, body, {'Content-Type':'application/json','X-MEC-Time':stamp,
                                               'X-MEC-Signature': mac})
                with opener.open(request,timeout=2) as response:
                    result = json.load(response)
                self.emit('boxer_command', (snapshot['pin'],result))
            except (OSError, ValueError, KeyError):
                continue
