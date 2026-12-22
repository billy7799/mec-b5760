#!/usr/bin/env python3
"""MYIR MYC-LR3576 / DX-M1 USB camera GUI with local face registration."""
import argparse
from pathlib import Path
import queue
import multiprocessing as mp
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont, ImageOps
from backend import find_sdk, find_models, open_camera, Pipeline, camera_candidates
from core import Gallery, model_hash, registration_reason

COCO = ('person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush').split()

def capture_stream(args, output, errors, stop):
    """Separate process: stalled V4L2 read cannot block the GUI's shutdown."""
    cap=None
    output.cancel_join_thread()
    try:
        cap,frame,path=open_camera(args.camera,args.width,args.height,args.fps)
        sequence=0
        while not stop.is_set():
            sequence+=1
            item=(sequence,time.monotonic(),frame,path)
            try:output.put_nowait(item)
            except queue.Full:
                try:output.get_nowait()
                except queue.Empty:pass
                try:output.put_nowait(item)
                except queue.Full:pass
            ok,frame=cap.read()
            if not ok or frame is None:raise RuntimeError('카메라 연결이 끊어졌거나 프레임 읽기에 실패했습니다.')
    except Exception as e:errors.put(str(e))
    finally:
        if cap is not None:cap.release()

class Capture:
    def __init__(self,args,stop):
        ctx=mp.get_context('spawn')
        self.capture_stop=ctx.Event(); self.output=ctx.Queue(maxsize=1); self.errors=ctx.Queue()
        self.path=''; self.latest=None
        self.process=ctx.Process(target=capture_stream,args=(args,self.output,self.errors,self.capture_stop),daemon=True)
    def get(self):
        try:raise RuntimeError(self.errors.get_nowait())
        except queue.Empty:pass
        try:
            seq,stamp,frame,self.path=self.output.get_nowait()
            self.latest=(seq,stamp,frame)
        except queue.Empty:pass
        if not self.process.is_alive():raise RuntimeError('카메라 프로세스가 종료되었습니다. USB 연결과 권한을 확인하세요.')
        return self.latest
    def close(self):
        self.capture_stop.set(); self.process.join(.5)
        if self.process.is_alive():self.process.terminate(); self.process.join(.5)
        if self.process.is_alive():self.process.kill(); self.process.join(.5)
        for q in [getattr(self,'output',None),getattr(self,'errors',None)]:
            if q is not None:q.close()

class App:
    def __init__(self,root,args):
        self.root=root; self.args=args; self.worker=None; self.stop=threading.Event()
        self.messages=queue.Queue(); self.frames=queue.Queue(maxsize=1)
        self.gallery=None; self.packet=None; self.closing=False
        root.title('MYIR MYC-LR3576 | DEEPX DX-M1 | USB Camera')
        root.geometry('1280x800'); root.minsize(900,480)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.columnconfigure(0,weight=1); root.rowconfigure(1,weight=1)
        top=ttk.Frame(root,padding=8); top.grid(row=0,column=0,sticky='ew')
        self.start_btn=ttk.Button(top,text='시작',command=self.start); self.start_btn.pack(side='left')
        self.stop_btn=ttk.Button(top,text='정지',command=self.halt,state='disabled'); self.stop_btn.pack(side='left',padx=6)
        ttk.Button(top,text='전체 화면',command=lambda:root.attributes('-fullscreen',not root.attributes('-fullscreen'))).pack(side='left')
        ttk.Button(top,text='종료',command=self.close).pack(side='right')
        root.bind('<Escape>',lambda e:root.attributes('-fullscreen',False))
        self.stats=tk.StringVar(value='대기'); ttk.Label(top,textvariable=self.stats).pack(side='left',padx=12)
        body=ttk.Frame(root); body.grid(row=1,column=0,sticky='nsew'); body.columnconfigure(0,weight=1); body.rowconfigure(0,weight=1)
        self.video=tk.Label(body,bg='#101820',text='시작 버튼을 누르세요.',fg='white'); self.video.grid(row=0,column=0,sticky='nsew')
        side=ttk.Frame(body,padding=12,width=300); side.grid(row=0,column=1,sticky='ns'); side.grid_propagate(False)
        side.columnconfigure(0,weight=1)
        side.rowconfigure(7, weight=1)
        ttk.Label(side,text='얼굴 등록',font=('',16,'bold')).grid(row=0,column=0,sticky='w')
        self.preview_size = 180
        self.preview_box = ttk.Frame(side, height=self.preview_size)
        self.preview_box.grid(row=1,column=0,pady=(4,6),sticky='ew')
        self.preview=tk.Label(self.preview_box,bg='#22313b',fg='white',text='정면 얼굴 대기')
        self.preview.place(relwidth=1, relheight=1)
        root.bind('<Configure>', self.resize_preview, add='+')
        ttk.Label(side,text='등록 이름').grid(row=2,column=0,sticky='w')
        register = ttk.Frame(side)
        register.grid(row=3,column=0,sticky='ew',pady=3)
        self.name=tk.StringVar(); self.entry=ttk.Entry(register,textvariable=self.name,font=('',13),width=10)
        self.entry.pack(side='left',fill='x',expand=True,padx=(0,4))
        self.entry.bind('<Return>',lambda e:self.register())
        self.register_btn=ttk.Button(register,text='현재 얼굴 등록',command=self.register,state='disabled')
        self.register_btn.pack(side='right')
        self.hint=tk.StringVar(value='카메라를 시작하세요.')
        ttk.Label(side,textvariable=self.hint,wraplength=270).grid(row=5,column=0,sticky='w',pady=2)
        names_header = ttk.Frame(side)
        names_header.grid(row=6,column=0,sticky='ew',pady=(4,2))
        ttk.Label(names_header,text='등록된 사람').pack(side='left')
        ttk.Button(names_header,text='선택한 사람 삭제',command=self.delete).pack(side='right')
        names_panel = ttk.Frame(side)
        names_panel.grid(row=7,column=0,sticky='nsew',pady=(0,4))
        self.names=tk.Listbox(names_panel,height=1,exportselection=False,font=('',12))
        names_scroll = ttk.Scrollbar(names_panel,orient='vertical',command=self.names.yview)
        self.names.configure(yscrollcommand=names_scroll.set)
        names_scroll.pack(side='right',fill='y')
        self.names.pack(side='left',fill='both',expand=True)
        threshold_controls = ttk.Frame(side)
        threshold_controls.grid(row=9,column=0,sticky='ew')
        ttk.Label(threshold_controls,text='식별 임계값').pack(side='left')
        self.threshold=tk.DoubleVar(value=args.rec_threshold)
        self.threshold_label=ttk.Label(threshold_controls,width=5)
        self.threshold_label.pack(side='right')
        ttk.Scale(threshold_controls,from_=.2,to=.8,variable=self.threshold,
                  orient='horizontal',length=90).pack(side='left',fill='x',expand=True,padx=5)
        self.status=tk.StringVar(value='기본 1280×720 / MJPG / DX-M1')
        ttk.Label(root,textvariable=self.status,padding=6,wraplength=1100).grid(row=2,column=0,sticky='ew')
        self.font=None
        for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
            if Path(p).exists(): self.font=ImageFont.truetype(p,22); break
        self.root.after(50,self.poll)
    def resize_preview(self, event):
        if event.widget is self.root:
            size = 112 if event.height < 600 else 180
            if size != self.preview_size:
                self.preview_size = size
                self.preview_box.configure(height=size)

    def start(self):
        if self.worker and self.worker.is_alive(): return
        self.packet=None; self.gallery=None
        while not self.messages.empty(): self.messages.get_nowait()
        while not self.frames.empty(): self.frames.get_nowait()
        self.stop=threading.Event()
        self.start_btn.configure(state='disabled'); self.stop_btn.configure(state='normal')
        self.status.set('모델 초기화 중…'); self.hint.set('모델 초기화 중…')
        self.worker=threading.Thread(target=self.work,daemon=True,name='inference'); self.worker.start()
    def work(self):
        capture=None
        try:
            sdk=find_sdk(self.args.sdk)
            models=find_models(sdk,{r:getattr(self.args,r+'_model') for r in ['object','face','recognition']})
            pipeline=Pipeline(sdk,models,self.args.score,self.args.face_score,self.args.max_faces)
            self.messages.put(('ready',model_hash(models['recognition'])))
            if self.stop.is_set(): return
            capture=Capture(self.args,self.stop); capture.process.start(); last=0
            while not self.stop.is_set():
                latest=capture.get()
                if latest is None or latest[0]==last:
                    self.stop.wait(.005); continue
                last,stamp,frame=latest
                t=time.monotonic(); result=pipeline.process(frame)
                result.update(frame=frame,stamp=stamp,seconds=time.monotonic()-t,camera=capture.path)
                if self.frames.full():
                    try:self.frames.get_nowait()
                    except queue.Empty:pass
                self.frames.put_nowait(result)
        except Exception as e:
            traceback.print_exc(); self.messages.put(('error',str(e)))
        finally:
            self.stop.set()
            if capture: capture.close()
            self.messages.put(('done',None))
    def halt(self):
        self.stop.set(); self.packet=None; self.register_btn.configure(state='disabled')
        self.stop_btn.configure(state='disabled'); self.status.set('정지 중…'); self.hint.set('카메라 정지 중')
    def refresh_names(self):
        self.names.delete(0,'end')
        if self.gallery:
            for n in self.gallery.names(): self.names.insert('end',n)
    def reason(self):
        if not self.packet or self.stop.is_set() or not self.gallery: return '최신 얼굴 영상을 기다려 주세요.'
        p=self.packet
        return registration_reason(p['people'],p['face_count'],time.monotonic()-p['stamp'],len(p['recognized'])==1)
    def register(self):
        reason=self.reason()
        if reason: messagebox.showinfo('얼굴 등록',reason,parent=self.root); return
        name=self.name.get().strip()
        if not name: self.hint.set('등록 이름을 입력하세요.'); self.entry.focus_set(); return
        # Freeze the exact face/embedding shown when the button was pressed.
        vector=self.packet['recognized'][0]['embedding'].copy()
        replace=name in self.gallery.entries
        if replace and not messagebox.askyesno('얼굴 갱신',f'{name}의 등록 얼굴을 현재 얼굴로 변경할까요?',parent=self.root):return
        try:
            self.gallery.add(name,vector,replace=replace); self.refresh_names()
            self.status.set(f'얼굴 등록 완료: {name}'); self.entry.focus_set()
        except Exception as e: messagebox.showerror('등록 실패',str(e),parent=self.root)
    def delete(self):
        sel=self.names.curselection()
        if not sel or not self.gallery:return
        name=self.names.get(sel[0])
        if not messagebox.askyesno('등록 삭제',f'{name}의 등록 정보를 삭제할까요?',parent=self.root):return
        try:self.gallery.delete(name); self.refresh_names(); self.status.set(f'삭제 완료: {name}')
        except Exception as e:messagebox.showerror('삭제 실패',str(e),parent=self.root)
    def show(self,p):
        frame=p['frame'].copy()
        for d in p['objects']:
            x1,y1,x2,y2=map(int,d.box)
            label=COCO[d.class_id] if 0<=d.class_id<len(COCO) else str(d.class_id)
            color=(40,220,40) if d.class_id==0 else (255,170,40)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f'{label} {d.confidence:.2f}',(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        for f in p['associated']:
            x1,y1,x2,y2=map(int,f.box); cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,255),2)
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); draw=ImageDraw.Draw(image)
        for f in p['recognized']:
            name,score=self.gallery.match(f['embedding'],self.threshold.get()) if self.gallery else ('Unknown',0)
            x1,y1,x2,y2=map(int,f['box']); draw.text((x1,min(image.height-28,y2+2)),f'{name} ({score:.2f})',font=self.font,fill='#ffff00',stroke_width=1,stroke_fill='black')
        w=max(1,self.video.winfo_width()); h=max(1,self.video.winfo_height())
        resample = getattr(Image, 'Resampling', Image).BILINEAR
        if self.root.winfo_height() < 600:
            image = ImageOps.fit(image, (w, h), method=resample)
        else:
            image.thumbnail((w,h), resample)
        self.video_image=ImageTk.PhotoImage(image); self.video.configure(image=self.video_image,text='')
        self.stats.set(f'AI {1/max(p["seconds"],1e-6):.1f} FPS | 사람 {p["people"]} | 얼굴 {p["face_count"]}')
        if len(p['recognized'])==1 and p['people']==1 and p['face_count']==1:
            crop=Image.fromarray(cv2.cvtColor(p['recognized'][0]['crop'],cv2.COLOR_BGR2RGB)).resize((self.preview_size, self.preview_size))
            self.face_image=ImageTk.PhotoImage(crop); self.preview.configure(image=self.face_image,text='')
        else:self.preview.configure(image='',text='정면 얼굴 한 명이 필요합니다.')
        self.status.set(f'{p["camera"]} | {p["frame"].shape[1]}×{p["frame"].shape[0]} | DB: {self.args.data_dir}')
    def poll(self):
        try:
            while True:
                kind,value=self.messages.get_nowait()
                if kind=='ready':
                    try:self.gallery=Gallery(Path(self.args.data_dir)/'gallery.json',value); self.refresh_names()
                    except Exception as e:self.halt(); self.status.set(str(e)); messagebox.showerror('얼굴 DB 오류',str(e),parent=self.root)
                elif kind=='error': self.status.set(value); messagebox.showerror('실행 오류',value,parent=self.root)
                elif kind=='done': self.packet=None
        except queue.Empty:pass
        if not self.stop.is_set():
            try:
                self.packet=self.frames.get_nowait(); self.show(self.packet)
            except queue.Empty:pass
        running=bool(self.worker and self.worker.is_alive())
        if not running:
            self.start_btn.configure(state='normal'); self.stop_btn.configure(state='disabled')
        reason=self.reason(); self.hint.set(reason or '현재 얼굴을 등록할 수 있습니다.')
        self.register_btn.configure(state='disabled' if reason else 'normal')
        self.threshold_label.configure(text=f'{self.threshold.get():.2f}')
        if self.packet and time.monotonic()-self.packet['stamp']>1:
            self.preview.configure(image='',text='최신 얼굴 영상 대기')
        if self.closing:
            if not running:self.root.destroy(); return
            self.status.set('카메라와 DX-M1 작업 종료 대기 중…')
        self.root.after(60,self.poll)
    def close(self):
        self.closing=True; self.halt()

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdk'); p.add_argument('--camera',help='자동 검색 또는 /dev/videoN')
    p.add_argument('--data-dir',default=str(Path(__file__).resolve().parent/'data'))
    for role in ['object','face','recognition']:p.add_argument('--'+role+'-model')
    p.add_argument('--width',type=int,default=1280); p.add_argument('--height',type=int,default=720)
    p.add_argument('--fps',type=int,default=30); p.add_argument('--score',type=float,default=.35)
    p.add_argument('--face-score',type=float,default=.5); p.add_argument('--rec-threshold',type=float,default=.45)
    p.add_argument('--max-faces',type=int,default=5)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--check', action='store_true', help='모델 추론, 카메라 검색 및 등록 DB 점검')
    checks.add_argument('--check-model-only', action='store_true', help='카메라 없이 DX-M1 모델 추론 점검')
    a=p.parse_args()
    if min(a.width,a.height,a.fps,a.max_faces)<=0:p.error('해상도/FPS/max-faces는 양수여야 합니다.')
    if not all(0<x<1 for x in [a.score,a.face_score,a.rec_threshold]):p.error('임계값은 0과 1 사이여야 합니다.')
    return a

def main():
    a=arguments()
    if a.check or a.check_model_only:
        sdk=find_sdk(a.sdk); models=find_models(sdk,{r:getattr(a,r+'_model') for r in ['object','face','recognition']})
        pipe=Pipeline(sdk,models,a.score,a.face_score,a.max_faces)
        image=np.zeros((720,1280,3),np.uint8)
        # Explicitly exercise every engine, even with no person in the black image.
        print('[CHECK] objects:',len(pipe.objects.run(image)))
        print('[CHECK] faces:',len(pipe.faces.run(image)))
        emb=pipe.rec.run(np.zeros((112,112,3),np.uint8))
        print('[CHECK] embedding:',np.asarray(emb[0].embedding).shape)
        if a.check:
            print('[CHECK] camera candidates:', camera_candidates(a.camera))
            Gallery(Path(a.data_dir) / 'gallery.json', model_hash(models['recognition']))
            print('[CHECK] model inference and gallery checks passed. Camera streaming is checked by Start.')
        else:
            print('[CHECK] DX-M1 model inference passed.')
        return
    root=tk.Tk(); App(root,a); root.mainloop()
if __name__=='__main__':main()
