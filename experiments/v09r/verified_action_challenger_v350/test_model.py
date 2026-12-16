import unittest
import numpy as np
import torch
from run350 import claimed,score_response,second
from rfl_verified_action_challenger_v350 import Challenger,tables,forecast,relation,prep,take

class Checks(unittest.TestCase):
    def test_alias_is_equality_not_same_action_today(self):
        x=lambda v:[[None,None,k] for k in v]
        self.assertEqual(relation(x([1,2,0]),x([1,2,0]),1),0)
        self.assertEqual(relation(x([1,2,0]),x([1,2,1]),1),1)
        self.assertEqual(relation(x([1,2,0]),x([1,0,1]),1),2)
        self.assertTrue(claimed(2,0,1))
        self.assertFalse(claimed(2,3,1))
        self.assertFalse(claimed(3,0,1))
    def test_forecasts_and_decline(self):
        before=np.array([[.19,.3,.51]])
        x,p=prep(np.zeros((1,42),'f'),np.zeros((1,48),'f'),np.zeros(1),np.ones(1),np.array([1]),before)
        self.assertEqual(x.shape,(1,100))
        n=np.zeros((1,333));n[:,9:117].reshape(1,4,9,3)[...,0]=60
        a,c,y=tables(n,p);h,alt,q,v=forecast(a,c,y,np.array([0]),np.array([1]))
        np.testing.assert_allclose(y.sum(-1),1.)
        np.testing.assert_allclose(a.reshape(-1,3,3).sum(-1),before[:,[1,2,0]],atol=1e-6)
        np.testing.assert_allclose(alt[0],h[0]);self.assertTrue((v[...,6:]==0).all());self.assertIn(q[0],(2,3))
        np.testing.assert_array_equal(take(np.array([1,1,1]),np.array([3,3,3]),np.array([.1,0.,-.1]),np.array([.05,.4,0.])),[1,3,-1])
    def test_paid_losses_with_empty_slot(self):
        torch.set_num_threads(1);r=np.random.default_rng(350)
        n=32;x=r.normal(size=(n,100)).astype('f');lp=np.zeros((n,9),'f')
        z=r.integers(9,size=n);b=r.integers(4,size=(n,2));rr=r.integers(3,size=(n,2));y=r.integers(3,size=(n,2))
        b[::2,1]=-1;rr[::2,1]=-1;y[::2,1]=-1
        g=Challenger(4,.002);g.add(x,lp,z,b,rr,y,(b>=0).astype(float));loss=g.fit(3,16);self.assertTrue(np.isfinite(loss))
        a,f,p=g.table(x,lp);np.testing.assert_allclose(p.sum(-1),1.,atol=1e-6)

if __name__=='__main__':unittest.main()
