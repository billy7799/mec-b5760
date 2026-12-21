import unittest
from types import SimpleNamespace
from app import App

class LifecycleTests(unittest.TestCase):
    def test_no_new_jobs_may_start_after_close(self):
        app=App.__new__(App); app.closing=True
        for method in ['start_stt','start_record','play_audio','file_stt']:
            with self.subTest(method=method): getattr(app,method)()
    def test_playback_stop_escalates_if_process_ignores_terminate(self):
        app=App.__new__(App)
        calls=[]; callbacks=[]
        app.play=SimpleNamespace(poll=lambda:None,terminate=lambda:calls.append('terminate'),kill=lambda:calls.append('kill'))
        app.root=SimpleNamespace(after=lambda delay,fn,*args:callbacks.append((delay,fn,args)))
        app.stop_play()
        self.assertEqual(calls,['terminate'])
        self.assertTrue(callbacks)
        _,fn,args=callbacks.pop(); fn(*args)
        self.assertEqual(calls,['terminate','kill'])
