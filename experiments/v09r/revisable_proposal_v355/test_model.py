import unittest
import numpy as np
import torch
from run355 import Learner,grid,inputs,matching,offers,plans,value

class ProposalTests(unittest.TestCase):
    def test_grid_marginalizes_unseen_anchor_and_keeps_old(self):
        b=np.array([0])
        p0=np.array([[.2,.5,.3]],dtype='f')
        p=np.full((1,4,3),1/3,dtype='f')
        h=np.zeros((1,39),dtype='f')
        old,m,gain=grid(h,p0,p,b)
        np.testing.assert_allclose(old,p0)
        np.testing.assert_allclose(m[0,0],p0[0])
        np.testing.assert_allclose(m[0,1:],p[0,1:])
        np.testing.assert_allclose(gain[0,1],(.2+.5)/3,atol=1e-7)
        h[0,3+9+2]=-11  # Change only an alternate conditional for one possible old result.
        _,rev,_=grid(h,p0,p,b)
        self.assertLess(rev[0,1,2],m[0,1,2])
        np.testing.assert_array_equal(rev[0,0],m[0,0])

    def test_offers_keep_old_on_ties_and_block_nominal(self):
        p=np.array([[[.1,.7,.2],[.1,.1,.8],[.2,.6,.2],[.1,.6,.3]]],dtype='f')
        self.assertEqual(offers(p,np.array([1]),np.array([2])).tolist(),[3])
        p[0,3]=[.2,.6,.2]
        self.assertEqual(offers(p,np.array([1]),np.array([2])).tolist(),[2])

    def test_one_comparison_per_group_two_clearly_legal_alternatives(self):
        g=np.array([1,1,2,2,1])
        co=np.array([0,0,1,1,1])
        n=np.tile(0,len(g))
        b=np.tile(1,len(g))
        q=np.tile([0.,0.,.3,.1],(len(g),1))
        w=np.tile([0.,0.,.1,.3],(len(g),1))
        rows=plans(co,g,n,b,q,w,np.random.default_rng(17))
        self.assertEqual(sorted(i for r in rows for i in r['sites']),list(range(len(g))))
        self.assertEqual(len(rows),3)
        for r in rows:
            self.assertEqual((r['favorite'],r['frozen']),(2,3))
            self.assertEqual(sorted(r['order']),[2,3])
            self.assertEqual(r['R'],r['U'] if r['diffuse'] else 2)
            self.assertEqual(r['w'],2/3 if r['R']==2 else 2.)

    def test_repeated_actual_comparisons_can_raise_a_distinct_proposal(self):
        n=256
        x=np.zeros((n,90),'f')
        b=np.zeros(n,dtype=int)
        m=np.full(n,2,dtype=int)
        nominal=np.full(n,1,dtype=int)
        p0=np.tile(np.array([.30,.35,.35],'f'),(n,1))
        pg=np.tile(np.array([.3,.4,.3],'f'),(n,4,1))
        y0=np.full(n,-1,dtype=int)
        y1=np.ones(n,dtype=int)
        xx=inputs(x,b,p0)
        self.assertEqual(xx.shape,(n,93))
        h=Learner(161,.002)
        self.assertTrue((offers(h.predict(xx,p0,pg,b)[1],nominal,b)==0).all())
        h.fit(xx,p0,pg,m,y0,y1,np.ones(n,dtype='f'),128,64)
        _,z,_=h.predict(xx,p0,pg,b)
        self.assertTrue((offers(z,nominal,b)==2).all())
        self.assertTrue((value(z)[:,2]>0.).all())

    def test_matched_counts_keep_origin(self):
        g=np.array([0,0,1,1,1])
        picks=np.array([False,True,False,True,True])
        r=matching(g,picks,dict(RFm=-np.arange(5),Um=np.arange(5)),np.arange(5)[::-1])
        for v in r.values():
            self.assertEqual((v[g==0].sum(),v[g==1].sum()),(1,2))
        self.assertTrue(r['RFm'][0])
        self.assertTrue(r['Um'][1])

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
