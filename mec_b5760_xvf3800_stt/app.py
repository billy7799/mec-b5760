#!/usr/bin/env python3
"""MYIR MEC-B5760 / Ubuntu 22.04 / XVF3800 STT window."""
import argparse
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
from backend import Capture, DOA, Inference, WaveSink
from core import parse_devices
from backends import LABELS, SENSEVOICE, WHISPER
from mec_boxer_sender import CONFIG_PATH as BOXER_CONFIG, Forwarder
from mec_control_client import ControlClient
import secrets

log=logging.getLogger(__name__)

class UILog(logging.Handler):
    def __init__(self,events): super().__init__(); self.events=events
    def emit(self,record):
        try: self.events.put_nowait(('log',self.format(record)))
        except queue.Full: pass

class App:
    def __init__(self,root,args):
        self.root,self.args=root,args
        self.work=Path(args.work_dir).expanduser().resolve()
        for name in ['logs','recordings','transcripts']: (self.work/name).mkdir(parents=True,exist_ok=True)
        self.events=queue.Queue(maxsize=2000)
        self.logfile=self.work/'logs'/'app.log'
        fmt=logging.Formatter('%(asctime)s %(levelname)s [%(threadName)s] %(message)s')
        fh=RotatingFileHandler(self.logfile,maxBytes=5*1024*1024,backupCount=5,encoding='utf-8')
        fh.setFormatter(fmt)
        ui=UILog(self.events); ui.setFormatter(fmt)
        logging.basicConfig(level=logging.INFO,handlers=[fh,ui],force=True)
        self.capture=None; self.play=None; self.play_err=None
        self.recording=False; self.closing=False
        self.stt=threading.Event(); self.sink=WaveSink()
        self.settings=None
        self.infer=Inference(self.emit); self.infer.start()
        self.doa=DOA(self.emit,args.usb_serial); self.doa.start()
        self.boxer = Forwarder(self.emit)
        self.boxer.start()
        self.control = ControlClient(self.emit)
        self.control_instance = secrets.token_hex(16)
        self.control_pin = ''
        self.control_ticket = None
        self.control_finished = None
        self.control_seen = 0
        self.control_error = ''
        self.build()
        self.set_boxer_mode()
        self.control.start()
        sensevoice = Path(args.model_dir).expanduser()
        whisper = Path(args.whisper_dir).expanduser()
        if not (sensevoice / 'sense-voice-encoder.rknn').is_file() and all(
            (whisper / name).is_file() for name in (
                'whisper_encoder_base_20s.rknn', 'whisper_decoder_base_20s.rknn',
                'mel_80_filters.txt', 'vocab_zh.txt'
            )
        ):
            self.engine_label.set(LABELS[WHISPER])
            self.change_engine(None)
            log.info('Default engine: Whisper RKNN (%s)', whisper)
        self.refresh_devices()
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.after(100,self.poll)
        log.info('App start uname=%s python=%s work=%s',os.uname(),os.sys.version,self.work)
        log.info('Logs=%s; microphone PCM=16000 Hz S16_LE; backend selection is recorded with each transcript',self.logfile)
    def emit(self,kind,value):
        try: self.events.put_nowait((kind,value))
        except queue.Full:
            if kind not in ('meter','doa','log'): log.error('UI queue full: %s %s',kind,value)
    def build(self):
        r=self.root
        r.title('MYIR MEC-B5760 | ReSpeaker XVF3800 | STT')
        r.geometry('1280x820'); r.minsize(1024,400)
        r.columnconfigure(0,weight=1); r.rowconfigure(1,weight=1)
        top=ttk.Frame(r,padding=(10,5)); top.grid(row=0,column=0,sticky='ew')
        top.columnconfigure(1,weight=1)
        self.model=tk.StringVar(value=self.args.model_dir)
        self.engine_kind=SENSEVOICE
        self.engine_paths={key: self.args.whisper_dir for key in LABELS}
        self.engine_paths[SENSEVOICE]=self.args.model_dir
        self.engine_label=tk.StringVar(value=LABELS[SENSEVOICE])
        self.capture_var=tk.StringVar(); self.play_var=tk.StringVar()
        self.channels=tk.StringVar(value=str(self.args.channels)); self.channel=tk.StringVar(value=str(self.args.channel))
        self.lang=tk.StringVar(value='ko'); self.itn=tk.BooleanVar(value=False)
        self.endms=tk.StringVar(value='600')
        ttk.Label(top,text='모델 폴더').grid(row=0,column=0,sticky='w',padx=4)
        ttk.Entry(top,textvariable=self.model).grid(row=0,column=1,sticky='ew')
        ttk.Button(top,text='폴더 선택',command=self.choose_model).grid(row=0,column=2,padx=4)
        ttk.Label(top,text='Recording device').grid(row=1,column=0,sticky='w',padx=4,pady=2)
        self.cap_combo=ttk.Combobox(top,textvariable=self.capture_var,width=80)
        self.cap_combo.grid(row=1,column=1,sticky='ew')
        ttk.Button(top,text='장치 새로고침',command=self.refresh_devices).grid(row=1,column=2,padx=4)
        ttk.Label(top,text='Playback device').grid(row=2,column=0,sticky='w',padx=4,pady=2)
        self.play_combo=ttk.Combobox(top,textvariable=self.play_var,width=80)
        self.play_combo.grid(row=2,column=1,sticky='ew')
        ttk.Button(top,text='로그 폴더',command=lambda:self.open_folder(self.work/'logs')).grid(row=2,column=2,padx=4)
        opts=ttk.Frame(top); opts.grid(row=3,column=0,columnspan=3,sticky='ew',pady=6)
        for label,var,values,width in [('캡처 채널 수',self.channels,['1','2','4','6'],4),('사용 ch (0부터)',self.channel,['0','1','2','3','4','5'],4),('언어',self.lang,['ko','en','auto','zh','ja','yue'],6),('문장 종료 무음 ms',self.endms,['300','600','900','1200'],6)]:
            ttk.Label(opts,text=label).pack(side='left',padx=(7,2))
            control=ttk.Combobox(opts,textvariable=var,values=values,width=width)
            control.pack(side='left')
            if var is self.lang: self.lang_control=control
        self.itn_control=ttk.Checkbutton(opts,text='ITN',variable=self.itn)
        self.itn_control.pack(side='left',padx=8)
        self.doa_enabled = tk.BooleanVar(value=False)
        self.doa_check = ttk.Checkbutton(opts, text='DOA 사용', variable=self.doa_enabled,
                                        command=self.update_doa_visibility)
        self.doa_check.pack(side='left', padx=8)
        engines=ttk.Frame(top); engines.grid(row=4,column=0,columnspan=3,sticky='ew',pady=4)
        ttk.Label(engines,text='STT 엔진').pack(side='left',padx=(7,6))
        combo=ttk.Combobox(engines,textvariable=self.engine_label,values=list(LABELS.values()),
                           state='readonly',width=34)
        combo.pack(side='left')
        combo.bind('<<ComboboxSelected>>',self.change_engine)
        self.boxer_enabled = tk.BooleanVar(value=BOXER_CONFIG.is_file())
        self.boxer_status = tk.StringVar(value='BOXER 대기 중' if BOXER_CONFIG.is_file() else 'BOXER 미설정')
        ttk.Checkbutton(engines,text='BOXER 전송',variable=self.boxer_enabled,command=self.set_boxer_mode).pack(side='left',padx=8)
        ttk.Label(engines,textvariable=self.boxer_status,wraplength=440).pack(side='left',padx=8)
        self.control_label = tk.StringVar()
        ttk.Label(engines,textvariable=self.control_label).pack(side='right',padx=6)
        main=ttk.Frame(r,padding=(10,0)); main.grid(row=1,column=0,sticky='nsew')
        main.columnconfigure(0,weight=1); main.rowconfigure(2,weight=1)
        bar=ttk.Frame(main); bar.grid(row=0,column=0,sticky='ew',pady=4)
        self.start_btn=ttk.Button(bar,text='마이크 STT 시작',command=self.start_stt); self.start_btn.pack(side='left',padx=3)
        self.stop_btn=ttk.Button(bar,text='입력/STT 중지',command=self.stop_capture)
        self.stop_btn.pack(side='left',padx=3)
        ttk.Button(bar,text='화면 지우기',command=lambda:self.text.delete('1.0','end')).pack(side='left',padx=3)
        ttk.Button(bar,text='문자 저장',command=self.save_text).pack(side='left',padx=3)
        self.status=tk.StringVar(value='대기 중')
        self.wav_toggle = ttk.Button(bar, text='WAV 도구', command=self.toggle_wav_tools)
        self.wav_toggle.pack(side='right')
        ttk.Label(bar,textvariable=self.status).pack(side='left',padx=8)
        self.tabs=ttk.Notebook(main); self.tabs.grid(row=2,column=0,sticky='nsew')
        self.text=ScrolledText(self.tabs,wrap='word',font=('Noto Sans CJK KR',14),width=55)
        self.logs=ScrolledText(self.tabs,wrap='word',font=('Monospace',10),state='disabled',width=55)
        self.tabs.add(self.text,text='STT 결과'); self.tabs.add(self.logs,text='디버그 로그')
        side=ttk.Frame(main)
        side.grid(row=2,column=1,sticky='ns',padx=(10,0))
        self.doa_panel = ttk.LabelFrame(side, text='음성 방향 · DOA', padding=8)
        self.doa_panel.grid(row=0, column=0, sticky='ew', pady=(0, 6))
        self.canvas=tk.Canvas(self.doa_panel,width=270,height=270,bg='#142330',highlightthickness=0)
        self.canvas.pack()
        self.doa_text=tk.StringVar(value='DOA: --° / Speech: --')
        ttk.Label(self.doa_panel,textvariable=self.doa_text,font=('Sans',15,'bold')).pack(pady=6)
        self.doa_status=tk.StringVar(value='USB 연결 중...')
        ttk.Label(self.doa_panel,textvariable=self.doa_status,wraplength=270).pack(pady=4)
        ttk.Label(self.doa_panel,text='0°는 장치 기준입니다.\n화면은 0° 위쪽, 90° 오른쪽 표시.',
                  wraplength=270).pack(pady=4)
        self.draw_doa(None, False)
        self.update_doa_visibility()
        summary = ttk.Frame(main)
        summary.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(0, 5))
        self.npu=tk.StringVar(value='NPU: 모델 초기화 전')
        self.meter=tk.StringVar(value='RMS: -- / VAD: --')
        self.pending=tk.StringVar(value='STT 대기열: 0 / 4')
        ttk.Label(summary,textvariable=self.pending).pack(side='right',padx=8)
        ttk.Label(summary,textvariable=self.meter).pack(side='right',padx=8)
        ttk.Label(summary,textvariable=self.npu).pack(side='left',fill='x',expand=True)
        rec=ttk.LabelFrame(r,text='WAV 녹음 · 파일 STT · 재생',padding=8)
        self.wav_tools = rec
        rec.grid(row=2,column=0,sticky='ew',padx=10,pady=6)
        rec.columnconfigure(0,weight=1)
        rec.grid_remove()
        row=ttk.Frame(rec); row.grid(row=0,column=0,sticky='ew')
        self.rec_btn=ttk.Button(row,text='녹음 시작',command=self.start_record); self.rec_btn.pack(side='left',padx=3)
        ttk.Button(row,text='녹음 중지',command=self.stop_record).pack(side='left',padx=3)
        self.rec_status=tk.StringVar(value='16 kHz / 16-bit / 선택한 입력 채널을 mono WAV로 저장')
        ttk.Label(row,textvariable=self.rec_status).pack(side='left',padx=10)
        self.wav=tk.StringVar()
        ttk.Entry(rec,textvariable=self.wav).grid(row=1,column=0,sticky='ew',pady=7)
        buttons=ttk.Frame(rec); buttons.grid(row=2,column=0,sticky='ew')
        for label,fn in [('파일 선택',self.choose_wav),('파일 STT',self.file_stt),('재생',self.play_audio),('재생 중지',self.stop_play)]:
            ttk.Button(buttons,text=label,command=fn).pack(side='left',padx=3)
        self.play_status=tk.StringVar(value='재생 대기')
        ttk.Label(buttons,textvariable=self.play_status).pack(side='left',padx=10)
        ttk.Button(buttons,text='녹음 폴더',command=lambda:self.open_folder(self.work/'recordings')).pack(side='right')
        ttk.Button(bar,text='종료',command=self.close).pack(side='right',padx=3)

    def toggle_wav_tools(self):
        if self.wav_tools.winfo_manager():
            self.wav_tools.grid_remove()
            self.wav_toggle.configure(text='WAV 도구')
        else:
            self.wav_tools.grid()
            self.wav_toggle.configure(text='WAV 도구 닫기')
    @staticmethod
    def device(var): return var.get().split(' | ',1)[0].strip()
    def refresh_devices(self):
        if self.capture is not None:
            messagebox.showinfo('장치','입력을 중지한 뒤 장치 목록을 갱신하세요.'); return
        for cmd,combo,var,preferred in [('arecord',self.cap_combo,self.capture_var,'Array'),('aplay',self.play_combo,self.play_var,'rockchipes8388')]:
            try:
                env=dict(os.environ,LC_ALL='C')
                p=subprocess.run([cmd,'-l'],capture_output=True,text=True,timeout=3,env=env)
                log.info('%s -l rc=%d\n%s\n%s',cmd,p.returncode,p.stdout,p.stderr)
                if p.returncode: raise RuntimeError(p.stderr.strip() or f'{cmd} -l failed')
                rows=parse_devices(p.stdout)
                labels=[d['label'] for d in rows]
                combo['values']=labels
                if not rows:
                    var.set(''); log.warning('%s: 장치 없음',cmd); continue
                current=self.device(var)
                chosen=next((d for d in rows if d['alsa']==current),None)
                if chosen is None and cmd=='arecord':
                    chosen=next((d for d in rows if any(
                        hint in d['name'].casefold() for hint in ('xvf3800','respeaker','re-speaker')
                    )),None)
                if chosen is None: chosen=next((d for d in rows if d['card']==preferred),rows[0])
                var.set(chosen['label'])
            except Exception as e:
                log.exception('Device enumeration failed'); self.status.set(str(e))
    def change_engine(self,_event):
        if self.capture is not None:
            self.engine_label.set(LABELS[self.engine_kind])
            self.status.set('마이크 입력을 중지한 뒤 엔진을 변경하세요.')
            return
        self.engine_paths[self.engine_kind]=self.model.get()
        self.engine_kind=next(key for key,label in LABELS.items() if label==self.engine_label.get())
        self.model.set(self.engine_paths[self.engine_kind])
        if self.engine_kind==SENSEVOICE:
            self.lang_control.configure(values=('ko','en','auto','zh','ja','yue'))
            self.itn_control.configure(state='normal')
        else:
            self.lang_control.configure(values=('ko','en','zh','ja'))
            if self.lang.get() not in ('ko','en','zh','ja'): self.lang.set('ko')
            self.itn_control.configure(state='disabled')

    def get_settings(self):
        path=str(Path(self.model.get()).expanduser().resolve())
        if not Path(path).is_dir(): raise ValueError('모델 폴더를 선택하세요.')
        return path,self.lang.get(),self.itn.get() if self.engine_kind==SENSEVOICE else False,self.engine_kind
    def ensure_capture(self):
        if self.play is not None: raise ValueError('재생을 중지한 뒤 마이크 입력을 시작하세요.')
        if self.capture is not None:
            if self.capture.stop_event.is_set(): raise ValueError('입력 종료를 기다려 주세요.')
            return
        device=self.device(self.capture_var)
        chs=int(self.channels.get()); ch=int(self.channel.get()); end=int(self.endms.get())
        if not device or not 1<=chs<=8 or not 0<=ch<chs or not 150<=end<=3000:
            raise ValueError('입력 장치 / 채널 수 / ch 번호 / 종료 무음(150~3000ms)을 확인하세요.')
        self.capture=Capture(device,chs,ch,self.sink,self.stt,
            lambda pcm:self.infer.submit('mic',pcm,self.settings),self.emit,self.work/'logs'/'arecord.log',end)
        self.capture.start()
        log.info('Selected recording device: %s',self.capture_var.get())
    def set_boxer_mode(self):
        if self.stt.is_set():
            self.stop_capture()
        self.control_pin = f'{secrets.randbelow(1000000):06d}'
        self.control_seen = 0
        self.control_ticket = None
        self.control_finished = None
        self.control_error = ''
        self.update_stt_buttons()

    def update_stt_buttons(self):
        remote = self.boxer_enabled.get()
        self.start_btn.configure(state='disabled' if self.closing or remote or self.stt.is_set() else 'normal')
        self.stop_btn.configure(state='disabled' if self.closing or remote else 'normal')
        self.control_label.set(('BOXER 웹 연결 코드  ' + self.control_pin) if remote else '')

    def handle_boxer_command(self, pin, command):
        if pin != self.control_pin or not self.boxer_enabled.get() or self.closing:
            return
        self.control_seen = time.monotonic()
        ticket = (command['boot'], command['sequence'])
        if ticket == self.control_ticket:
            return
        self.control_ticket = ticket
        if command['running']:
            self.control_error = ''
            self.start_stt(remote=True)
        elif self.stt.is_set():
            self.stop_capture()

    def start_stt(self, remote=False):
        if self.closing: return
        if self.stt.is_set(): return
        try:
            settings=self.get_settings()
            if not self.infer.submit('load',None,settings):
                raise RuntimeError('STT 대기열이 가득 찼습니다.')
            self.settings=settings
            self.stt.set()
            self.ensure_capture()
            self.start_btn.configure(state='disabled')
            self.status.set('마이크 STT 활성 / 문장 종료 후 결과 표시')
        except Exception as e:
            self.stt.clear()
            if remote:
                self.control_error = str(e)
                self.status.set('BOXER STT 시작 실패: '+str(e))
            else:
                messagebox.showerror('STT 시작',str(e))
    def finish_remote_utterance(self, capture):
        if (self.closing or not self.boxer_enabled.get() or self.control_ticket is None
                or self.control_finished == self.control_ticket or self.capture is not capture
                or not self.stt.is_set() or capture.stop_event.is_set()):
            return
        self.control_finished = self.control_ticket
        if self.recording:
            self.stt.clear()
            self.update_stt_buttons()
        else:
            self.stop_capture()
        self.status.set('발화 종료 감지 / 마지막 문장 처리 중')

    def stop_capture(self):
        # Capture flushes the last utterance before reporting capture_done.
        if self.capture:
            self.capture.stop(); self.status.set('입력 중지 중... 마지막 문장 처리')
    def start_record(self):
        if self.closing: return
        if self.recording: return
        try:
            path=self.work/'recordings'/f'rec_{datetime.now():%Y%m%d_%H%M%S_%f}.wav'
            self.sink.start(path)
            self.ensure_capture()
            self.recording=True
            self.rec_btn.configure(state='disabled')
            self.rec_status.set(f'녹음 중: {path.name}')
            log.info('Recording started: %s',path)
        except Exception as e:
            self.sink.stop(); messagebox.showerror('녹음 시작',str(e))
    def stop_record(self):
        try:
            saved=self.sink.stop()
            if saved: self.record_saved(str(saved))
            if not self.stt.is_set(): self.stop_capture()
        except Exception as e: messagebox.showerror('WAV 저장',str(e))
    def record_saved(self,path):
        self.recording=False
        self.rec_btn.configure(state='disabled' if self.closing else 'normal'); self.wav.set(path)
        self.rec_status.set(f'저장 완료: {Path(path).name}')
        log.info('WAV saved: %s bytes=%d',path,Path(path).stat().st_size)
    def choose_model(self):
        path=filedialog.askdirectory()
        if path: self.model.set(path)
    def choose_wav(self):
        path=filedialog.askopenfilename(filetypes=[('Audio','*.wav *.mp3 *.flac *.m4a *.ogg'),('All','*')])
        if path: self.wav.set(path)
    def file_stt(self):
        if self.closing: return
        try:
            if self.capture is not None: raise ValueError('마이크 입력을 중지한 뒤 파일 STT를 실행하세요.')
            path=Path(self.wav.get()).expanduser().resolve()
            if not path.is_file(): raise ValueError('음성 파일을 선택하세요.')
            if self.infer.submit('file',str(path),self.get_settings()): self.status.set('파일 STT 대기/처리 중...')
        except Exception as e: messagebox.showerror('파일 STT',str(e))
    def play_audio(self):
        if self.closing: return
        try:
            if self.capture is not None: raise ValueError('입력/STT 중지 후 재생하세요.')
            if self.play is not None: return
            path=Path(self.wav.get()).expanduser().resolve()
            if not path.is_file(): raise ValueError('재생할 WAV 파일을 선택하세요.')
            # aplay only supports PCM WAV; recording files are always compatible.
            import wave
            with wave.open(str(path),'rb'): pass
            device=self.device(self.play_var)
            if not device: raise ValueError('Playback device를 선택하세요.')
            cmd=['aplay','-D',device,str(path)]
            self.play_err=open(self.work/'logs'/'aplay.log','ab',buffering=0)
            self.play=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=self.play_err)
            self.play_status.set(f'재생 중: {device}')
            log.info('Playback command: %s device=%s',cmd,self.play_var.get())
        except Exception as e:
            if self.play_err: self.play_err.close(); self.play_err=None
            messagebox.showerror('재생',str(e))
    def stop_play(self):
        if self.play and self.play.poll() is None:
            proc=self.play
            proc.terminate()
            self.root.after(1000,self.kill_play_if_running,proc)
    @staticmethod
    def kill_play_if_running(proc):
        if proc.poll() is None: proc.kill()
    def update_doa_visibility(self):
        if self.doa_enabled.get():
            self.doa_panel.grid()
        else:
            self.doa_panel.grid_remove()

    def draw_doa(self,angle,speech):
        c=self.canvas; c.delete('all'); x=y=135; radius=100
        c.create_oval(35,35,235,235,outline='#c7d9e5',width=2)
        for a,label in [(0,'0°'),(90,'90°'),(180,'180°'),(270,'270°')]:
            rad=math.radians(a-90)
            c.create_text(x+120*math.cos(rad),y+120*math.sin(rad),text=label,fill='white')
        if angle is None: c.create_text(x,y,text='DOA --',fill='#d5a85b'); return
        rad=math.radians(angle-90)
        c.create_line(x,y,x+90*math.cos(rad),y+90*math.sin(rad),arrow='last',width=6,fill='#45dfab' if speech else '#788c99')
    def save_text(self):
        content=self.text.get('1.0','end-1c')
        path=self.work/'transcripts'/f'text_{datetime.now():%Y%m%d_%H%M%S_%f}.txt'
        try: path.write_text(content,encoding='utf-8'); self.status.set(f'문자 저장: {path.name}')
        except Exception as e: messagebox.showerror('문자 저장',str(e))
    def open_folder(self,path):
        try: subprocess.Popen(['xdg-open',str(path)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError as e: self.status.set(str(e))
    def poll(self):
        if self.play is not None and self.play.poll() is not None:
            rc=self.play.wait(); self.play=None
            if self.play_err: self.play_err.close(); self.play_err=None
            self.play_status.set(f'재생 종료 (rc={rc})'+(' — logs/aplay.log 확인' if rc else ''))
            log.info('Playback ended rc=%d',rc)
        for _ in range(300):
            try: kind,value=self.events.get_nowait()
            except queue.Empty: break
            if kind=='log':
                self.logs.configure(state='normal'); self.logs.insert('end',value+'\n')
                if int(self.logs.index('end-1c').split('.')[0])>700: self.logs.delete('1.0','101.0')
                self.logs.see('end'); self.logs.configure(state='disabled')
            elif kind=='doa':
                angle,speech=value; self.draw_doa(angle,speech)
                self.doa_text.set(f'DOA: {angle}° / Speech: {"ON" if speech else "OFF"}')
                self.doa_status.set('USB 2886:001a 연결됨')
            elif kind=='doa_error':
                self.doa_status.set('DOA 오류: '+value); self.doa_text.set('DOA: --° / Speech: --'); self.draw_doa(None,False)
            elif kind=='meter':
                rms,speech=value; self.meter.set(f'RMS: {rms:.5f} / VAD: {"음성" if speech else "무음"}')
            elif kind=='npu': self.npu.set(value)
            elif kind=='queue': self.pending.set(f'STT 대기열: {value} / 4')
            elif kind=='record_saved': self.record_saved(value)
            elif kind=='capture_done':
                self.capture=None; self.stt.clear(); self.update_stt_buttons()
                if value:
                    self.control_error = str(value)
                self.status.set(('입력 오류: '+value) if value else '입력 중지됨 / 대기 중인 STT 결과는 계속 처리')
            elif kind=='utterance_end': self.finish_remote_utterance(value)
            elif kind=='capture_status': self.status.set(value)
            elif kind=='boxer_command':
                self.handle_boxer_command(*value)
            elif kind=='boxer_status':
                self.boxer_status.set(value)
                log.info('%s', value)
            elif kind=='boxer_result':
                self.boxer_status.set('BOXER 입력란으로 전달됨')
                log.info('BOXER draft %s accepted',value['id'])
            elif kind=='result':
                text = value['text'].strip()
                if (not self.closing and value['source'] == 'MIC' and self.boxer_enabled.get()
                        and any(ch.isalnum() for ch in text)):
                    if len(text) > 600:
                        self.boxer_status.set('BOXER 입력 한도 초과 (600자)')
                    elif self.boxer.submit(text):
                        self.boxer_status.set('BOXER 전송 대기열에 추가됨')
                self.text.insert('end',f'[{value["time"]}] {value["backend"]} / {value["source"]}  ({value["elapsed_seconds"]:.2f}s)\n{value["text"] or "(인식 문자 없음)"}\n\n'); self.text.see('end')
                try:
                    path=self.work/'transcripts'/f'{datetime.now():%Y%m%d}.jsonl'
                    with path.open('a',encoding='utf-8') as f: f.write(json.dumps(value,ensure_ascii=False)+'\n')
                except OSError: log.exception('Transcript write failed'); self.status.set('문자 자동 저장 실패: 디스크 공간/권한 확인')
            elif kind in ('error','asr_error','warning'):
                self.status.set(value)
                if kind=='asr_error':
                    self.control_error = value
                    self.npu.set('STT 오류: '+value[:240]); self.stop_capture()
            elif kind=='file_done': self.status.set(f'파일 STT 완료: {Path(value).name}')
        if self.boxer_enabled.get() and self.stt.is_set() and time.monotonic()-self.control_seen > 6:
            self.control_error = 'BOXER 연결이 끊겨 STT를 중지했습니다.'
            self.stop_capture()
        self.control.snapshot = dict(instance=self.control_instance, pin=self.control_pin,
            armed=self.boxer_enabled.get() and not self.closing,
            active=self.stt.is_set() and self.capture is not None, ack=self.control_ticket,
            finished=self.control_finished,
            error=self.control_error)
        if self.closing:
            if all(not t.is_alive() for t in [self.infer,self.doa]+([self.capture] if self.capture else [])) and self.play is None:
                self.root.destroy(); return
        self.root.after(100,self.poll)
    def close(self):
        if self.closing: return
        self.closing=True
        self.stop_capture(); self.stop_play()
        self.infer.stop_event.set(); self.doa.stop_event.set()
        self.boxer.stop_event.set()
        self.control.stop_event.set()
        self.update_stt_buttons()
        self.status.set('종료 중: 녹음 파일 마무리 및 NPU 해제 대기...')
        for widget in (self.start_btn,self.rec_btn): widget.configure(state='disabled')
        log.info('Shutdown requested; pending inference jobs will be cancelled')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',default='~/SenseVoiceSmall-RK3576')
    p.add_argument('--work-dir',default='~/nfs/myir_xvf3800_stt/data')
    p.add_argument('--whisper-dir',default='~/nfs/Whisper-Base-RK3576')
    p.add_argument('--channels',type=int,default=2)
    p.add_argument('--channel',type=int,default=1)
    p.add_argument('--usb-serial',default='')
    args=p.parse_args()
    root=tk.Tk(); app=App(root,args)
    signal.signal(signal.SIGINT,lambda *_:app.close())
    signal.signal(signal.SIGTERM,lambda *_:app.close())
    root.mainloop()
if __name__=='__main__': main()
