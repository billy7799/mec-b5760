import unittest
import numpy as np
from core import parse_devices, split_frames, decode_doa, Segmenter, decode_ctc

class CoreTests(unittest.TestCase):
    def test_card_id_survives_renumbering(self):
        rows=parse_devices('card 7: Array [reSpeaker XVF3800 4-Mic Array], device 0: USB Audio [USB Audio]\ncard 0: rockchipes8388 [rockchip-es8388], device 0: HiFi [HiFi]')
        self.assertEqual(rows[0]['alsa'], 'plughw:CARD=Array,DEV=0')
        self.assertIn('card 7', rows[0]['label'])
        self.assertIn('reSpeaker XVF3800', rows[0]['label'])
    def test_fragmented_pipe_read_does_not_drop_samples(self):
        frames, tail=split_frames(b'abcdefg',4)
        self.assertEqual(frames,[b'abcd']); self.assertEqual(tail,b'efg')
        frames, tail=split_frames(tail+b'hijkl',4)
        self.assertEqual(frames,[b'efgh',b'ijkl']); self.assertEqual(tail,b'')
    def test_doa_above_255_and_invalid_response(self):
        self.assertEqual(decode_doa(bytes([0,14,1,1,0])),(270,True))
        for b in [b'',bytes([0,1,0]),bytes([3,1,0,0,0]),bytes([0,255,255,1,0])]:
            with self.assertRaises(ValueError): decode_doa(b)
    def test_vad_flushes_last_words_on_stop(self):
        s=Segmenter(trigger=2,pre_frames=3,end_frames=2,min_frames=2,max_frames=9)
        for b,voice in [(b'0',False),(b'1',True),(b'2',True),(b'3',True)]:
            self.assertIsNone(s.push(b,voice))
        self.assertEqual(s.flush(),b'0123'); self.assertIsNone(s.flush())
    def test_vad_closes_at_silence_and_at_maximum(self):
        s=Segmenter(trigger=1,pre_frames=1,end_frames=2,min_frames=1,max_frames=4)
        self.assertIsNone(s.push(b'a',True)); self.assertIsNone(s.push(b'b',False))
        self.assertEqual(s.push(b'c',False),b'abc')
        for x in [b'd',b'e',b'f']: self.assertIsNone(s.push(x,True))
        self.assertEqual(s.push(b'g',True),b'defg')
    def test_ctc_collapses_before_blank_removal_and_trims_padding(self):
        a=np.full((1,4,7),-5.0,dtype=np.float32)
        for i,t in enumerate([1,1,0,1,2,3,3]): a[0,t,i]=5
        self.assertEqual(decode_ctc(a,5,4),[1,1,2])
        a[0,0,0]=np.nan
        with self.assertRaises(ValueError): decode_ctc(a,5,4)
if __name__=='__main__': unittest.main()

class InvalidLogitsTests(unittest.TestCase):
    def test_truncated_encoder_time_axis_is_an_error(self):
        with self.assertRaises(ValueError): decode_ctc(np.zeros((1,4,3),np.float32),5,4)
