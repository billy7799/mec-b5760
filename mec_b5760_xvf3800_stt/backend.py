"""Capture, recording, NPU inference and USB workers. No Tk calls here."""
import logging
import os
import queue
import selectors
import subprocess
import threading
import time
import wave
from pathlib import Path
import numpy as np
from core import RATE, SAMPLES, FRAME_MS, Segmenter, decode_doa, split_frames
from backends import LABELS, open_engine

log=logging.getLogger(__name__)

class WaveSink:
    def __init__(self):
        self.lock=threading.Lock()
        self.wav=None
        self.path=None
    def start(self,path):
        with self.lock:
            if self.wav: raise RuntimeError('이미 녹음 중입니다.')
            path=Path(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            w=wave.open(str(path),'wb')
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
            self.wav,self.path=w,path
    def write(self,pcm):
        with self.lock:
            if self.wav: self.wav.writeframesraw(pcm)
    def stop(self):
        with self.lock:
            if not self.wav: return None
            self.wav.close()
            result=self.path
            self.wav=self.path=None
            return result

class Capture(threading.Thread):
    def __init__(self,device,channels,channel,sink,stt,submit,emit,stderr_path,end_ms=600):
        super().__init__(daemon=True,name='capture')
        self.device,self.channels,self.channel=device,channels,channel
        self.sink,self.stt,self.submit,self.emit=sink,stt,submit,emit
        self.stderr_path=stderr_path
        self.end_ms=end_ms
        self.stop_event=threading.Event()
    def stop(self): self.stop_event.set()
    def run(self):
        proc=None; seg=None; tail=b''; was_stt=False; failure=None
        try:
            import webrtcvad
            vad=webrtcvad.Vad(2)
            seg=Segmenter(end_frames=max(1,self.end_ms//FRAME_MS))
            cmd=['arecord','-q','-D',self.device,'-c',str(self.channels),'-r',str(RATE),'-f','S16_LE','-t','raw']
            log.info('Capture command: %s selected_channel=%d',cmd,self.channel)
            with open(self.stderr_path,'ab',buffering=0) as err:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,bufsize=0)
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout,selectors.EVENT_READ)
                    tail=b''; last=time.monotonic(); telemetry=0; was_stt=False
                    self.emit('capture_status',f'입력 중: {self.device} / {self.channels}ch → ch{self.channel}')
                    while not self.stop_event.is_set():
                        if not sel.select(0.2):
                            if proc.poll() is not None: raise RuntimeError(f'arecord 종료 rc={proc.returncode}; {self.stderr_path}')
                            if time.monotonic()-last>5: raise RuntimeError('오디오 입력이 5초 이상 멈췄습니다.')
                            continue
                        data=os.read(proc.stdout.fileno(),65536)
                        if not data: raise RuntimeError(f'arecord EOF: 장치/권한/채널 수 확인. {self.stderr_path}')
                        last=time.monotonic()
                        frames,tail=split_frames(tail+data,SAMPLES*2*self.channels)
                        for frame in frames:
                            pcm=np.frombuffer(frame,dtype='<i2').reshape(-1,self.channels)[:,self.channel].copy().tobytes()
                            self.sink.write(pcm)
                            audio=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768.0
                            rms=float(np.sqrt(np.mean(audio*audio)))
                            speech=bool(rms>=0.0005 and vad.is_speech(pcm,RATE))
                            enabled=self.stt.is_set()
                            if not enabled and was_stt:
                                part=seg.flush()
                                if part: self.submit(part)
                            if enabled:
                                part=seg.push(pcm,speech)
                                if part:
                                    self.submit(part)
                                    if seg.ended_by_silence:
                                        self.emit('utterance_end',self)
                            was_stt=enabled
                            if last-telemetry>0.1:
                                self.emit('meter',(rms,speech)); telemetry=last
        except Exception as e:
            failure=str(e)
            log.exception('Capture failed')
            self.emit('error',str(e))
        finally:
            # Preserve already captured PCM and the active utterance on EOF/error too.
            try:
                if seg is not None:
                    if tail:
                        end=len(tail)//(2*self.channels)*(2*self.channels)
                        if end:
                            pcm=np.frombuffer(tail[:end],dtype='<i2').reshape(-1,self.channels)[:,self.channel].copy().tobytes()
                            self.sink.write(pcm)
                            if was_stt:
                                part=seg.push(pcm,False)
                                if part: self.submit(part)
                    part=seg.flush()
                    if part: self.submit(part)
            except Exception as e:
                log.exception('Final audio flush failed'); self.emit('error',str(e))
            if proc:
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=1)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                if proc.stdout: proc.stdout.close()
            try:
                saved=self.sink.stop()
                if saved: self.emit('record_saved',str(saved))
            except Exception as e:
                log.exception('WAV finalization failed'); self.emit('error',str(e))
            self.emit('capture_done',failure)

class Inference(threading.Thread):
    def __init__(self,emit):
        super().__init__(daemon=True,name='inference')
        self.emit=emit
        self.jobs=queue.Queue(maxsize=4)
        self.stop_event=threading.Event()
        self.engine=None
        self.model_key=None
    def submit(self,kind,payload,settings):
        try:
            self.jobs.put_nowait((kind,payload,settings))
            return True
        except queue.Full:
            log.warning('Inference queue full; rejected %s audio/job',kind)
            self.emit('warning','STT 대기열 초과: 이번 음성 인식 생략 (WAV 녹음은 계속됩니다).')
            return False
    def run(self):
        try:
            while not self.stop_event.is_set():
                try: kind,payload,settings=self.jobs.get(timeout=0.2)
                except queue.Empty: continue
                try:
                    path,lang,itn,backend=settings
                    model_key=(backend,path)
                    if self.model_key!=model_key:
                        if self.engine: self.engine.close()
                        self.engine=None; self.model_key=None
                        label=LABELS[backend]
                        self.emit('npu',f'{label} 로딩 중...')
                        self.engine=open_engine(backend,path)
                        self.model_key=model_key
                        self.emit('npu',f'{label} 초기화 완료')
                    if kind=='load': continue
                    if kind=='file':
                        # bounded PCM streaming; ffmpeg diagnostics captured by communicate-like reader.
                        self.transcribe_file(Path(payload),lang,itn)
                    else:
                        self.recognize(payload,lang,itn,'MIC')
                except Exception as e:
                    log.exception('Inference job failed kind=%s',kind)
                    self.emit('asr_error',str(e))
                finally:
                    self.jobs.task_done()
                    self.emit('queue',self.jobs.qsize())
        finally:
            if self.engine: self.engine.close()
    def recognize(self,pcm,lang,itn,source):
        audio=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768.0
        t=time.monotonic()
        text=self.engine.transcribe(audio,lang,itn)
        duration=len(audio)/RATE
        elapsed=time.monotonic()-t
        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        log.info('STT engine=%s source=%s audio=%.3fs elapsed=%.3fs RTF=%.3f rms=%.5f peak=%.5f text=%r',
                 self.model_key[0],source,duration,elapsed,elapsed/max(duration,0.001),rms,peak,text)
        self.emit('result',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),source=source,text=text,
                               audio_seconds=duration,elapsed_seconds=elapsed,backend=self.model_key[0]))
    def transcribe_file(self,path,lang,itn):
        import tempfile
        # Convert once on disk, read in bounded windows; no full-file RAM allocation.
        if not path.is_file(): raise FileNotFoundError(str(path))
        with tempfile.TemporaryDirectory(prefix='myir_stt_') as td:
            dest=Path(td)/'mono.wav'
            cmd=['ffmpeg','-nostdin','-v','error','-y','-i',str(path),'-ac','1','-ar',str(RATE),'-c:a','pcm_s16le',str(dest)]
            with (Path(td)/'ffmpeg.log').open('w+b') as err:
                proc=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=err)
                try:
                    deadline=time.monotonic()+600
                    while proc.poll() is None:
                        if self.stop_event.wait(0.1): return
                        if time.monotonic()>deadline: raise TimeoutError('ffmpeg 변환 600초 초과')
                    if proc.returncode:
                        err.seek(0)
                        raise RuntimeError('ffmpeg: '+err.read(8192).decode(errors='replace'))
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try: proc.wait(timeout=1)
                        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            if self.stop_event.is_set(): return
            with wave.open(str(dest),'rb') as w:
                offset=0
                while not self.stop_event.is_set():
                    pcm=w.readframes(8*RATE)
                    if not pcm: break
                    self.recognize(pcm,lang,itn,f'{path.name} @{offset}s')
                    offset+=8
        self.emit('file_done',str(path))

class DOA(threading.Thread):
    def __init__(self,emit,serial=''):
        super().__init__(daemon=True,name='doa')
        self.emit=emit; self.serial=serial; self.stop_event=threading.Event()
    def run(self):
        dev=None; last_log=0
        try:
            import usb.core
            import usb.util
            while not self.stop_event.is_set():
                try:
                    if dev is None:
                        matches=list(usb.core.find(find_all=True,idVendor=0x2886,idProduct=0x001a))
                        if self.serial: matches=[d for d in matches if d.serial_number==self.serial]
                        if len(matches)!=1: raise RuntimeError(f'XVF3800 USB matches={len(matches)}; 여러 대이면 --usb-serial 지정')
                        dev=matches[0]
                    data=dev.ctrl_transfer(0xC0,0,0x92,20,5,timeout=500)
                    self.emit('doa',decode_doa(bytes(data)))
                    self.stop_event.wait(0.1)
                except Exception as e:
                    self.emit('doa_error',str(e))
                    if time.monotonic()-last_log>10:
                        log.warning('DOA unavailable: %s',e); last_log=time.monotonic()
                    if dev is not None: usb.util.dispose_resources(dev); dev=None
                    self.stop_event.wait(1)
        except Exception as e:
            log.exception('DOA worker failed'); self.emit('doa_error',str(e))
        finally:
            if dev is not None: usb.util.dispose_resources(dev)
