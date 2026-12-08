"""Run from an installed clone with the dependency versions in requirements.txt."""

import unittest
import cv2
import numpy as np
import reduced


class ReducedTransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        rng=np.random.default_rng(901)
        base=rng.integers(0,255,(36,36,3),dtype=np.uint8)
        cur=cv2.resize(base,(512,512),interpolation=cv2.INTER_CUBIC)
        cls.current=np.clip(cur.astype(float)+rng.normal(0,6,cur.shape),0,255).astype('uint8')
        cls.bank=reduced.witness.WitnessBank.load(reduced.ROOT/'contrast_bank.json')
        cls.frame=reduced.encode(cls.current,589,cls.bank)

    def test_wire_and_signs(self):
        shape, _, anchors=reduced.decode_packet(self.frame)
        self.assertEqual(tuple(shape),(512,512))
        self.assertGreaterEqual(len(anchors),4)
        info=reduced.frame_info(self.frame)
        self.assertLessEqual(info['bytes'],589)
        self.assertEqual(info['bytes'],18+info['preview_bytes']+5*len(anchors))
        locations=np.column_stack((anchors['x'],anchors['y']))
        expected=reduced.witness.measurements(reduced.witness.prepare(self.current),locations,self.bank.ids)>0
        transmitted=((anchors['code'][:,None]>>np.arange(32,dtype='uint64'))&1).astype(bool)
        np.testing.assert_array_equal(expected,transmitted)
        self.assertEqual(self.frame,reduced.encode(self.current,589,self.bank))

    def test_historical_map_and_grid_check(self):
        matrix=np.float32([[1,0,2],[0,1,-1]])
        archive=cv2.warpAffine(self.current,matrix,(512,512),borderMode=cv2.BORDER_REFLECT_101)
        shift,residual=reduced.estimate(self.frame,archive,self.bank)
        points=np.array([[128.,128.],[384.,128.],[256.,256.],[128.,384.],[384.,384.]])
        offsets=reduced.motion_at(points,(512,512),np.asarray(shift),residual)
        self.assertLess(np.linalg.norm(offsets-[2,-1],axis=1).mean(),1.)
        with self.assertRaises(ValueError):reduced.estimate(self.frame,archive[:-1],self.bank)
        corrupt=bytearray(self.frame);corrupt[-1]^=1
        with self.assertRaises(ValueError):reduced.estimate(bytes(corrupt),archive,self.bank)


if __name__=='__main__':unittest.main()
