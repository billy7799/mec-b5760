"""Hardware-independent ALSA, framing, segmentation and decoding helpers."""
import re
import struct
from collections import deque
import numpy as np

RATE = 16000
FRAME_MS = 30
SAMPLES = 480

def parse_devices(text):
    devices = []
    for m in re.finditer(r'^card (\d+): (\S+) \[(.*?)\], device (\d+): (.*)$', text, re.M):
        number, card, name, dev, detail = m.groups()
        alsa = f'plughw:CARD={card},DEV={dev}'
        devices.append(dict(alsa=alsa, card=card, name=name,
                            label=f'{alsa} | {name} | card {number}, device {dev} | {detail}'))
    return devices

def split_frames(data, size):
    end = len(data) // size * size
    return [data[i:i+size] for i in range(0, end, size)], data[end:]

def decode_doa(data):
    if len(data) != 5 or data[0] != 0:
        raise ValueError(f'Invalid DOA response: {bytes(data).hex()}')
    angle, speech = struct.unpack('<HH', bytes(data[1:5]))
    if angle > 359 or speech not in (0,1):
        raise ValueError(f'Invalid DOA values: {angle}, {speech}')
    return angle, bool(speech)

def decode_ctc(logits, valid_length, vocab_size):
    a = np.asarray(logits)
    if a.ndim != 3 or a.shape[0] != 1 or a.shape[1] != vocab_size:
        raise ValueError(f'Expected encoder output [1,vocab,time]; got {a.shape}')
    if not 1 <= valid_length <= a.shape[2]:
        raise ValueError(f'Invalid encoder time axis: {a.shape[2]} for {valid_length} frames')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite encoder output (NaN/Inf). Check model conversion/scaling.')
    ids = a[0,:,:valid_length].argmax(axis=0)
    unique = ids[np.r_[True, ids[1:] != ids[:-1]]]
    return [int(t) for t in unique if t != 0]

class Segmenter:
    def __init__(self, trigger=3, pre_frames=10, end_frames=20, min_frames=10, max_frames=266):
        if min(trigger,pre_frames,end_frames,min_frames,max_frames) < 1 or max_frames < min_frames:
            raise ValueError('Invalid VAD settings')
        self.trigger, self.end_frames, self.min_frames, self.max_frames = trigger,end_frames,min_frames,max_frames
        self.pre = deque(maxlen=max(pre_frames,trigger))
        self.parts = []
        self.count = self.silence = self.voiced = 0
        self.ended_by_silence = False
    def push(self, frame, speech):
        self.ended_by_silence = False
        if not self.parts:
            self.pre.append(frame)
            self.count = self.count + 1 if speech else 0
            if self.count < self.trigger: return None
            self.parts = list(self.pre)
            self.voiced = self.count
            self.pre.clear()
            self.count = 0
        else:
            self.parts.append(frame)
            self.voiced += int(speech)
            self.silence = 0 if speech else self.silence + 1
        self.ended_by_silence = self.silence >= self.end_frames
        if self.ended_by_silence or len(self.parts) >= self.max_frames:
            return self.flush()
        return None
    def flush(self):
        result = b''.join(self.parts) if self.voiced >= self.min_frames else None
        self.parts = []
        self.pre.clear()
        self.count = self.silence = self.voiced = 0
        return result
