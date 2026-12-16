import unittest
import numpy as np
import torch
from run349 import choose_group,C
from rfl_learned_observation_timing_v349 import Timer,joint,decisions,ID_DIAG,features,timer_x,select_goal

class Checks(unittest.TestCase):
    def test_joint_support_decisions_and_costs(self):
        raw=np.zeros((3,14),dtype=float)
        raw[0,4]=70;raw[0,8:]=-70;raw[0,12]=70 # now positive, wait negative
        raw[1,4]=70;raw[1,8:]=-70;raw[1,9]=70 # now negative, wait positive
        u,v=joint(raw)
        np.testing.assert_allclose(u.sum(axis=(1,2)),1.)
        np.testing.assert_array_equal(decisions(u),[1,2,0])
        self.assertEqual(float(v[0]),float(v[1]))
        self.assertGreater(float(v[2]),float(v[1]))
    def test_only_ordinary_learning_on_unpaid_rows_and_chunk_fit(self):
        torch.set_num_threads(1);rg=np.random.default_rng(39)
        op=[0,3,2,5,6,1,6,4,3];now=[1,5,2,4,4,1,4,3,3]
        x=features(op,2,now,1);self.assertEqual(x.shape,(42,))
        p0=rg.normal(size=(40,4)).astype('f');g=select_goal(p0)
        xf=timer_x(np.tile(x,(40,1)),rg.normal(size=(40,48)).astype('f'),g,np.zeros(40,int),np.ones((40,3))/3)
        n=Timer(1,.002);y=np.full((40,2),-1,int);y[::2]=rg.integers(3,size=(20,2));w=(y[:,0]>=0).astype('f')
        n.add(xf,p0,rg.integers(4,size=40),y,w);loss=n.fit(5,16);self.assertTrue(np.isfinite(loss))
        d,q,p=n.guess(xf);np.testing.assert_allclose(p.sum((1,2)),1.,atol=1e-6)
    def test_same_slots_probabilities(self):
        for seed in range(10):
            a=choose_group([0,1],np.array([1.,.01]),np.random.default_rng(seed))
            self.assertEqual(a['favored'],0);self.assertEqual(a['A'],a['U'] if a['blind'] else 0)
            self.assertEqual(a['w'],.5/(.25+.5*(a['A']==0)))
if __name__=='__main__':unittest.main()
