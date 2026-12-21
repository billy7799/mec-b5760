import tempfile
import unittest
from pathlib import Path
import numpy as np
from core import Gallery, registration_reason, align_face, ARCFACE_TEMPLATE

class CoreTests(unittest.TestCase):
    def test_gallery_persists_unicode_and_rejects_other_model(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'gallery.json'
            g = Gallery(p, 'model-A'); g.add('홍길동', [1,0,0])
            g = Gallery(p, 'model-A')
            self.assertEqual(g.match([1,0,0], .5)[0], '홍길동')
            self.assertEqual(g.match([0,1,0], .5)[0], 'Unknown')
            with self.assertRaises(ValueError): Gallery(p, 'model-B')
            with self.assertRaises(ValueError): g.add('홍길동', [1,0,0])
            with self.assertRaises(ValueError): g.add('zero', [0,0,0])
            with self.assertRaises(ValueError): g.add('nan', [float('nan'),0,1])
            g.delete('홍길동'); self.assertEqual(Gallery(p,'model-A').names(), [])
    def test_registration_rejects_multiple_and_stale_faces(self):
        self.assertIsNone(registration_reason(1,1,.1,True))
        for args in [(2,1,.1,True),(1,2,.1,True),(1,1,2,True),(1,1,.1,False),(0,0,0,False)]:
            self.assertIsNotNone(registration_reason(*args))
    def test_alignment_identity_and_bad_landmarks(self):
        img = np.zeros((112,112,3),np.uint8); img[40:60,50:60] = 255
        aligned = align_face(img, ARCFACE_TEMPLATE)
        self.assertEqual(aligned.shape,(112,112,3))
        self.assertLess(np.abs(aligned.astype(float)-img).mean(),1)
        with self.assertRaises(ValueError): align_face(img,np.zeros((5,2)))

if __name__ == '__main__': unittest.main()
