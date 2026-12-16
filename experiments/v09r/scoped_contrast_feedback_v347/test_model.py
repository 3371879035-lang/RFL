import sys,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from run347 import selection,buckets,legacy_tight,C
from rfl_scoped_contrast_feedback_v347 import Scope,evidence,dist,mix,OTH,after_weight,seek,U

class Math(unittest.TestCase):
    def test_trust_update_only_direction_on_a_changed_result(self):
        w=np.array([.5,.5]);r=np.array([.2,.4]);d=np.array([[.2,.5,.3],[.6,.1,.3]])
        self.assertEqual(evidence(r,d,0,0)[1],0)
        new=after_weight(w,evidence(r,d,0,1))
        np.testing.assert_allclose(new,[2./3.,.75])
        w2=after_weight(new,evidence(r,d,0,2))
        self.assertLess(w2[1],.5)
    def test_decision_value_preference_depends_on_directions(self):
        # Same topic, two peer origins. The two hypotheses disagree on action 0's value.
        r=np.full((2,4,4,2),.5);d=np.full((2,4,4,2,3),1./3.)
        d[:,0,1,0]=[.85,.1,.05];d[:,0,1,1]=[.05,.1,.85]
        tab=(np.full((2,4),.25),r,d);w=np.full((4,4,4,2),.5)
        out=seek(tab,w,[0,1],[0,1],3,1,[[2],[2]])
        self.assertGreater(out[0,0][0],0);self.assertEqual(out[0,1],(0.,0.))
        yd=np.zeros((2,4,4));yd[...,3]=1.
        for s in range(4):
            opts,dec,g,im,perm,blind,fav,pick,ws=selection(tab,w,[0,1],3,2,1,[[2],[2]],yd,np.random.default_rng(s))
            self.assertEqual(len(opts),4)
            self.assertEqual(ws['A'],(.25/(.5*.25+.5*(pick['A']==fav['A']))))
    def test_masked_observation_and_finite_fit(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(1);x=rng.normal(size=(64,11)).astype('f');k=np.arange(64)%4;z=(np.arange(64)//4)%4
        y=np.full((64,4),-1);b=(k+1)%4;ix=np.arange(64);y[ix,b]=np.where(ix%2==0,z,(z+1)%4)
        sc=Scope(nn.Linear(11,68),44,.5,.002)
        sc.remember(x,k,z,y,(y>=0).astype(float));loss=sc.fit(4,16)
        self.assertTrue(np.isfinite(loss));p,r,d=sc.tables(x,k)
        yhat=dist(*mix(r,d,sc.w[k]));np.testing.assert_allclose(yhat.sum(-1),1.,atol=2e-7)
        self.assertEqual(sc.counts.sum(),.5*4**4+len(z));self.assertEqual(len(sc.predict(x,k)),64)
if __name__=='__main__':unittest.main()
