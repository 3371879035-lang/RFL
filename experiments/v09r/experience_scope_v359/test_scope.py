import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np
import torch
from rfl_experience_scope_v359 import Scope,descriptor,influence,reallocate,predict,batch,D
from rfl_practice_value_of_declines_v358 import Memory

class ScopeTest(unittest.TestCase):
    def test_batch_is_real_prestate_update(self):
        rng=np.random.default_rng(38)
        for warm in (0,13):
            m=Memory(9,3)
            for s,y in zip(rng.normal(size=(warm,9)),rng.normal(size=warm)):m.add(s,y)
            a=rng.normal(size=(6,9));z=rng.normal(size=(8,9));y=rng.normal(size=6)
            initial=z@m.theta;proposed=initial+influence(z,a,m.P)@(y-a@m.theta)
            for s,o in zip(a,y):m.add(s,o)
            np.testing.assert_allclose(z@m.theta,proposed,atol=1e-12)
    def test_equal_mass_not_identical_propagation(self):
        b=torch.tensor([[[.4,-.6,0.],[0.,0.,0.],[.4,-.6,0.]]])
        l=torch.tensor([[[4.,0.,8.],[9.,2.,5.],[-4.,0.,8.]]])
        w=reallocate(b,l)
        torch.testing.assert_close(w.abs().sum(-1),b.abs().sum(-1))
        torch.testing.assert_close(reallocate(b,torch.ones_like(l)),b)
        self.assertGreater(w[0,0,0],b[0,0,0]);self.assertLess(w[0,2,0],b[0,2,0])
    def test_signal_boundary_and_neutral_init(self):
        op=[([0,4,0,2,2,0,3,1,2],2)];arr=[([1,3,0,2,1,1,3,1,2],1)]
        d=descriptor(op,arr,[1],[0],[3],np.array([[.2,.5,.3]]),np.array([-.1]),np.array([.5]))
        self.assertEqual(d.shape,(1,D))
        for n in (0,1,3):
            row=dict(z=d,x=np.tile(d,(n,1)),pre=np.array([-.1]),u=np.ones(n),e=np.full(n,.4),b=np.ones((1,n))*.2)
            m,_,_,_=predict(Scope(31),row)
            for k in ('A','E','R'):np.testing.assert_allclose(m[k],m['G'],atol=1e-7)
if __name__=='__main__':unittest.main()
