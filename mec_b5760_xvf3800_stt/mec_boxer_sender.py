"""Send finalized user utterances to BOXER without blocking the STT UI."""
import hashlib
import hmac
import json
from pathlib import Path
import queue
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener
from uuid import uuid4

CONFIG_PATH = Path.home() / '.config/mec-boxer-stt/sender.json'


def send_text(config, text, request_id=None):
    request_id = request_id or str(uuid4())
    body = json.dumps({'id': request_id, 'text': text}, ensure_ascii=False).encode('utf-8')
    key = bytes.fromhex(config['key'])
    opener = build_opener(ProxyHandler({}))
    for attempt in range(2):
        stamp = str(int(time.time()))
        signature = hmac.new(key, stamp.encode('ascii') + b'\n' + body, hashlib.sha256).hexdigest()
        request = Request(config['url'], body, {'Content-Type': 'application/json',
                          'X-MEC-Time': stamp, 'X-MEC-Signature': signature})
        try:
            with opener.open(request, timeout=395) as response:
                result = json.load(response)
                if result.get('id') != request_id or not (result.get('accepted') is True or result.get('answer')):
                    raise ValueError('BOXER 응답 형식 오류')
                return result
        except HTTPError as error:
            with error:
                detail = json.load(error)
            raise RuntimeError(detail.get('error', 'HTTP %s' % error.code)) from error
        except (URLError, TimeoutError, ConnectionError):
            if attempt:
                raise
            time.sleep(.5)


class Forwarder(threading.Thread):
    def __init__(self, emit):
        super().__init__(name='boxer-forwarder', daemon=True)
        self.emit = emit
        self.jobs = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()

    def submit(self, text):
        try:
            self.jobs.put_nowait(text)
            return True
        except queue.Full:
            self.emit('boxer_status', 'BOXER 대기열이 가득 찼습니다.')
            return False

    def run(self):
        while not self.stop_event.is_set():
            try:
                text = self.jobs.get(timeout=.25)
            except queue.Empty:
                continue
            if self.stop_event.is_set():
                break
            self.emit('boxer_status', 'BOXER 답변 대기 중…')
            try:
                config = json.loads(CONFIG_PATH.read_text())
                result = send_text(config, text)
                result['question'] = text
                self.emit('boxer_result', result)
            except Exception as error:
                self.emit('boxer_status', 'BOXER 전송/처리 오류: ' + str(error))
