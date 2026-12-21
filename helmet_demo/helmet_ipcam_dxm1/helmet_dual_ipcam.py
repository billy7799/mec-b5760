#!/usr/bin/env python3
"""Two independent RTSP readers, one serialized DX-M1 inference worker, OpenCV UI."""
import argparse
import json
import logging
import os
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Only helmet IDs are verified for this demo. Other IDs stay neutral until
# the exact ONNX metadata names are provided (model card may differ from weights).
LABELS = ['Hardhat', 'class_1', 'NO-Hardhat'] + ['class_%d' % i for i in range(3, 11)]
LOG = logging.getLogger('helmet')


def prepare(frame, size, mode):
    h, w = frame.shape[:2]
    if mode == 'letterbox':
        scale = min(size / w, size / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        px, py = (size - nw) // 2, (size - nh) // 2
        image = np.full((size, size, 3), 114, np.uint8)
        image[py:py+nh, px:px+nw] = cv2.resize(frame, (nw, nh))
        mapping = (nw / w, nh / h, px, py)
    else:
        image = cv2.resize(frame, (size, size))
        mapping = (size / w, size / h, 0, 0)
    # DX-COM log confirms normalization and HWC->CHW are fused in this DXNN.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image[None], dtype=np.uint8), mapping


def decode(outputs, mapping, frame_shape, conf, iou_threshold, selected, output_info=None):
    if len(outputs) != 1:
        raise ValueError('Expected one final YOLO11 output; got %d. See tensor log.' % len(outputs))
    arr = np.asarray(outputs[0])
    if arr.ndim == 1 and output_info:
        shape = tuple(int(x) for x in output_info[0]['shape'])
        if np.prod(shape) == arr.size:
            arr = arr.reshape(shape)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    # Standard exported YOLO11: xywh (4) + class probabilities; no objectness.
    # The supplied compiled weights have 14 channels = 4 + 10 classes.
    supported_channels = (14, 15)
    if arr.ndim != 2:
        raise ValueError('Unsupported output shape %s' % (arr.shape,))
    if arr.shape[0] in supported_channels and arr.shape[1] not in supported_channels:
        arr = arr.T
    elif arr.shape[1] not in supported_channels or arr.shape[0] in supported_channels:
        raise ValueError('Expected YOLO11 output [1,14,N]/[1,N,14] (10 classes) or 15 channels (11 classes), got %s' % (arr.shape,))
    num_classes = arr.shape[1] - 4
    if any(i < 0 or i >= num_classes for i in selected):
        raise ValueError('Selected class ID exceeds actual model class count %d' % num_classes)
    arr = arr.astype(np.float32)
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.size == 0:
        return []
    probs = arr[:, 4:]
    if probs.min() < -0.001 or probs.max() > 1.001:
        raise ValueError('Output scores are not probabilities. Raw head output is unsupported.')
    classes = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    keep = (scores >= conf) & np.isin(classes, selected) & (arr[:, 2] > 0) & (arr[:, 3] > 0)
    arr, classes, scores = arr[keep], classes[keep], scores[keep]
    if not len(arr):
        return []
    # Bound host-side NMS cost for crowded or badly calibrated inputs.
    order = np.argsort(scores)[::-1][:3000]
    arr, classes, scores = arr[order], classes[order], scores[order]
    boxes = np.column_stack((arr[:, 0]-arr[:, 2]/2, arr[:, 1]-arr[:, 3]/2,
                             arr[:, 0]+arr[:, 2]/2, arr[:, 1]+arr[:, 3]/2))
    indices = []
    for cls in np.unique(classes):
        candidates = np.where(classes == cls)[0]
        while candidates.size:
            idx = candidates[0]
            indices.append(idx)
            rest = candidates[1:]
            if not rest.size:
                break
            lt = np.maximum(boxes[idx, :2], boxes[rest, :2])
            rb = np.minimum(boxes[idx, 2:], boxes[rest, 2:])
            wh = np.maximum(0, rb-lt)
            intersection = wh[:, 0] * wh[:, 1]
            areas = np.maximum(0, boxes[:, 2]-boxes[:, 0]) * np.maximum(0, boxes[:, 3]-boxes[:, 1])
            overlap = intersection / np.maximum(areas[idx] + areas[rest] - intersection, 1e-9)
            candidates = rest[overlap <= iou_threshold]
    sx, sy, px, py = mapping
    h, w = frame_shape[:2]
    results = []
    for idx in sorted(indices, key=lambda j: -scores[j])[:300]:
        x1, y1, x2, y2 = boxes[idx]
        coords = [max(0, min(w-1, (x1-px)/sx)), max(0, min(h-1, (y1-py)/sy)),
                  max(0, min(w-1, (x2-px)/sx)), max(0, min(h-1, (y2-py)/sy))]
        if coords[2] > coords[0] and coords[3] > coords[1]:
            results.append((int(classes[idx]), float(scores[idx]), tuple(round(x) for x in coords)))
    return results


class Camera:
    def __init__(self, index, url, stop, timeout_ms):
        self.index, self.url, self.stop, self.timeout_ms = index, url, stop, timeout_ms
        self.lock = threading.Lock()
        self.frame, self.seq, self.stamp = None, 0, 0.0
        self.status = 'CONNECTING'
        self.result = None
        self.thread = threading.Thread(target=self.capture, daemon=True, name='camera%d' % index)

    def state(self):
        with self.lock:
            return self.frame, self.seq, self.stamp, self.status, self.result

    def capture(self):
        while not self.stop.is_set():
            cap = None
            try:
                cap = cv2.VideoCapture()
                params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms,
                          cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms]
                if not cap.open(self.url, cv2.CAP_FFMPEG, params):
                    raise RuntimeError('open')
                with self.lock:
                    self.status = 'LIVE'
                LOG.info('CAM%d connected', self.index)
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError('read')
                    with self.lock:
                        self.frame = frame
                        self.seq += 1
                        self.stamp = time.monotonic()
            except Exception:
                # Never log URL / exception text: RTSP credentials may be embedded.
                with self.lock:
                    self.status = 'RECONNECTING'
                LOG.warning('CAM%d disconnected/open failed; retry in 2 s', self.index)
            finally:
                if cap is not None:
                    cap.release()
            self.stop.wait(2)


class Detector:
    def __init__(self, engine, info, cameras, stop, config, stats):
        self.engine, self.info, self.cameras, self.stop = engine, info, cameras, stop
        self.config, self.stats = config, stats
        self.last = [-1, -1]
        self.prev = [0.0, 0.0]
        self.fps = [0.0, 0.0]
        self.thread = threading.Thread(target=self.loop, daemon=True, name='dx-inference')

    def loop(self):
        first = True
        while not self.stop.is_set():
            did_work = False
            for i, camera in enumerate(self.cameras):
                if self.stop.is_set():
                    return
                frame, seq, stamp, status, _ = camera.state()
                if frame is None or seq == self.last[i] or status != 'LIVE' or time.monotonic()-stamp > 3:
                    continue
                self.last[i] = seq
                did_work = True
                try:
                    start = time.monotonic()
                    data, mapping = prepare(frame, 640, self.config['resize_mode'])
                    t = time.monotonic()
                    outputs = self.engine.run(data)
                    inference_ms = (time.monotonic()-t)*1000
                    if first:
                        LOG.info('ACTUAL OUTPUTS: %s', [(np.asarray(a).shape, str(np.asarray(a).dtype)) for a in outputs])
                        first = False
                    detections = decode(outputs, mapping, frame.shape, self.config['confidence'],
                                        self.config['iou'], self.config['classes'], self.info)
                    end = time.monotonic()
                    if self.prev[i]:
                        current = 1 / max(end-self.prev[i], 1e-6)
                        self.fps[i] = current if not self.fps[i] else self.fps[i]*0.8 + current*0.2
                    self.prev[i] = end
                    with camera.lock:
                        # Keep the exact inferred frame with its boxes; never overlay on another frame.
                        camera.result = (frame, detections, stamp, end, self.fps[i], inference_ms)
                except Exception:
                    LOG.exception('Inference/postprocess failed on CAM%d', i+1)
                    self.stats['error'] = 'Inference failed: see log (tensor layout/runtime)'
                    self.stop.set()
                    return
            if not did_work:
                self.stop.wait(.01)


def fit(image, width, height):
    h, w = image.shape[:2]
    scale = min(width/w, height/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    panel = np.zeros((height, width, 3), np.uint8)
    resized = cv2.resize(image, (nw, nh))
    x, y = (width-nw)//2, (height-nh)//2
    panel[y:y+nh, x:x+nw] = resized
    return panel


def panel(camera, width, height):
    frame, seq, stamp, status, result = camera.state()
    now = time.monotonic()
    alive = status == 'LIVE' and now-stamp < 3
    summary = 'CAM%d | %s' % (camera.index, status if alive else 'OFFLINE / WAITING')
    bottom = 'Waiting for video / inference'
    if result:
        image, boxes, source_stamp, inferred_at, fps, ms = result
        image = image.copy()
        counts = {0: 0, 2: 0}
        for cls, score, (x1, y1, x2, y2) in boxes:
            counts[cls] = counts.get(cls, 0)+1
            color = (0, 210, 0) if cls == 0 else (0, 0, 255) if cls == 2 else (255, 180, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, '%s %.2f' % (LABELS[cls], score), (x1, max(22, y1-7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
        age = now-source_stamp
        if not alive or age > 3:
            image = (image * .35).astype(np.uint8)
            bottom = 'STALE: last inferred frame | age %.1fs' % age
        else:
            bottom = 'Helmet %d | No helmet %d | AI %.1f FPS | %.0f ms | age %.1fs' % (
                counts[0], counts[2], fps, ms, age)
    elif frame is not None:
        image = frame
    else:
        image = np.zeros((360, 640, 3), np.uint8)
    view = fit(image, width, height-88)
    canvas = np.full((height, width, 3), 25, np.uint8)
    canvas[44:height-44] = view
    cv2.putText(canvas, summary, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (80, 220, 80) if alive else (50, 100, 255), 2)
    cv2.putText(canvas, bottom, (12, height-16), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('cameras.json')))
    parser.add_argument('--check-model', action='store_true', help='Tensor info + one zero-input smoke inference; no cameras')
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    for key, default in [('confidence', .4), ('iou', .45), ('classes', [0, 2]),
                         ('resize_mode', 'stretch'), ('panel_width', 800), ('panel_height', 540),
                         ('timeout_ms', 5000), ('rtsp_transport', 'tcp')]:
        config.setdefault(key, default)
    if config['resize_mode'] not in ('stretch', 'letterbox'):
        raise ValueError('resize_mode must be stretch or letterbox')
    if not (0 < config['confidence'] <= 1 and 0 < config['iou'] <= 1):
        raise ValueError('confidence/iou must be in (0,1]')
    if not config['classes'] or any(type(x) is not int or x not in range(11) for x in config['classes']):
        raise ValueError('classes must be a nonempty list of IDs 0..10')
    if config['rtsp_transport'] not in ('tcp', 'udp'):
        raise ValueError('rtsp_transport must be tcp or udp')
    if int(config['panel_width']) < 400 or int(config['panel_height']) < 240:
        raise ValueError('panel dimensions too small')
    if int(config['timeout_ms']) < 1000:
        raise ValueError('timeout_ms must be >=1000')
    logdir = config_path.parent / 'logs'
    logdir.mkdir(exist_ok=True)
    logfile = logdir / ('helmet_%s.log' % datetime.now().strftime('%Y%m%d_%H%M%S'))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(str(logfile)), logging.StreamHandler()])
    # Silence OpenCV's own URL-containing diagnostics; Python logs use camera indices only.
    if hasattr(cv2, 'setLogLevel'):
        cv2.setLogLevel(0)
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;%s' % config['rtsp_transport']
    model = Path(config['model']).expanduser()
    if not model.is_absolute():
        model = config_path.parent / model
    if not model.is_file():
        raise FileNotFoundError('Missing DXNN: %s' % model)
    from dx_engine import InferenceEngine
    LOG.info('Loading %s', model)
    engine = InferenceEngine(str(model))
    inputs = engine.get_input_tensors_info()
    outputs_info = engine.get_output_tensors_info()
    LOG.info('INPUT TENSORS: %s', inputs)
    LOG.info('OUTPUT TENSORS: %s', outputs_info)
    if len(inputs) != 1 or tuple(inputs[0]['shape']) != (1, 640, 640, 3) or np.dtype(inputs[0]['dtype']) != np.dtype('uint8'):
        raise ValueError('This app requires compiled uint8 NHWC [1,640,640,3]. See input log.')
    # Fail fast on unsupported outputs before starting camera threads.
    trial = engine.run(np.zeros((1, 640, 640, 3), np.uint8))
    LOG.info('SMOKE OUTPUTS: %s', [(np.asarray(x).shape, str(np.asarray(x).dtype)) for x in trial])
    LOG.info('Decoder supports 14 channels (10 classes) and 15 channels (11 classes); helmet IDs: 0 / 2')
    decode(trial, (1, 1, 0, 0), (640, 640, 3), config['confidence'], config['iou'], config['classes'], outputs_info)
    if args.check_model:
        LOG.info('Model smoke check passed (this does not measure accuracy).')
        return
    urls = config.get('cameras', [])
    if len(urls) != 2:
        raise ValueError('Set exactly two RTSP URLs in cameras.json cameras[]')
    urls = [os.path.expandvars(url) for url in urls]
    if any(not url.startswith('rtsp://') or 'CAMERA_' in url or '${' in url for url in urls):
        raise ValueError('Replace both CAMERA_* placeholders with RTSP URLs in cameras.json')
    stop, stats = threading.Event(), {'error': None}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    cameras = [Camera(i+1, url, stop, int(config['timeout_ms'])) for i, url in enumerate(urls)]
    worker = Detector(engine, outputs_info, cameras, stop, config, stats)
    title = 'DX-M1 Helmet | 2 IP Cameras | Q/ESC: Exit | F: Fullscreen'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    width, height = int(config['panel_width']), int(config['panel_height'])
    cv2.resizeWindow(title, width*2, height)
    fullscreen = False
    try:
        for camera in cameras:
            camera.thread.start()
        worker.thread.start()
        while not stop.is_set():
            canvas = np.hstack([panel(c, width, height) for c in cameras])
            cv2.imshow(title, canvas)
            key = cv2.waitKey(20) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('f'), ord('F')):
                fullscreen = not fullscreen
                cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop.set()
        for c in cameras:
            c.thread.join(timeout=int(config['timeout_ms'])/1000+1)
        worker.thread.join(timeout=5)
        cv2.destroyAllWindows()
        LOG.info('Stopped; log: %s', logfile)
    if stats['error']:
        raise RuntimeError(stats['error'])


if __name__ == '__main__':
    main()
