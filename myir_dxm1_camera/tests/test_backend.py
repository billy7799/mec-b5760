import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from backend import Pipeline
from core import ARCFACE_TEMPLATE

class PipelineTests(unittest.TestCase):
    def make_pipeline(self,objects,faces):
        p=Pipeline.__new__(Pipeline); p.max_faces=5
        p.objects=SimpleNamespace(run=Mock(return_value=objects))
        p.faces=SimpleNamespace(run=Mock(return_value=faces))
        p.rec=SimpleNamespace(run=Mock(return_value=[SimpleNamespace(embedding=np.array([1.,0.,0.]))]))
        return p
    def test_no_person_skips_face_and_recognition(self):
        p=self.make_pipeline([SimpleNamespace(class_id=2,box=[0,0,112,112])],[])
        result=p.process(np.zeros((112,112,3),np.uint8))
        self.assertEqual(result['people'],0); p.faces.run.assert_not_called(); p.rec.run.assert_not_called()
    def test_face_outside_person_is_not_identified(self):
        p=self.make_pipeline([SimpleNamespace(class_id=0,box=[0,0,20,20])],
            [SimpleNamespace(box=[30,30,100,100],confidence=.9)])
        result=p.process(np.zeros((112,112,3),np.uint8))
        self.assertEqual(result['face_count'],1); self.assertEqual(result['recognized'],[])
    def test_aligned_single_person_recognized_but_multiple_faces_count_retained(self):
        face=SimpleNamespace(box=[20,20,100,110],confidence=.9,
            keypoints=[SimpleNamespace(x=float(x),y=float(y)) for x,y in ARCFACE_TEMPLATE])
        p=self.make_pipeline([SimpleNamespace(class_id=0,box=[0,0,112,112])],[face])
        image=np.random.default_rng(7).integers(0,255,(112,112,3),dtype=np.uint8)
        result=p.process(image)
        self.assertEqual(len(result['recognized']),1)
        self.assertAlmostEqual(np.linalg.norm(result['recognized'][0]['embedding']),1)
        # Face elsewhere in the frame still blocks registration, even if not associated.
        p.faces.run.return_value=[face,SimpleNamespace(box=[200,200,300,300],confidence=.9)]
        self.assertEqual(p.process(image)['face_count'],2)

if __name__=='__main__':unittest.main()

class CaptureShutdownTests(unittest.TestCase):
    def test_stalled_capture_is_forcibly_stopped_in_bounded_time(self):
        import multiprocessing as mp
        import time
        from app import Capture
        c=Capture.__new__(Capture)
        ctx=mp.get_context('spawn'); c.capture_stop=ctx.Event()
        c.process=ctx.Process(target=time.sleep,args=(20,),daemon=True)
        c.process.start(); start=time.monotonic()
        c.close()
        self.assertFalse(c.process.is_alive())
        self.assertLess(time.monotonic()-start,3)
