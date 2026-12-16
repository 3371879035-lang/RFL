import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from rfl_future_practice_value_v345 import Student,Library,TARGET,menu,priority,decode

class Mechanics(unittest.TestCase):
    def test_every_virtual_update_matches_direct_refit_and_actions(self):
        rng=np.random.default_rng(234);N=63;D=6;f=rng.normal(size=(N,D));q=rng.normal(0,.09,size=(N,4,2));k=rng.integers(4,size=N);z=rng.integers(4,size=N);y=rng.integers(4,size=(N,4));lam=7.
        L=Library(f,q,k,z,y);st=Student(D,lam);st.fit_memory(f,q,k,z,y,lam);phi=rng.normal(size=D);base=rng.normal(size=(4,2));before=st.decide(f,q,k);s=st.beta.copy();proj=L.projection(st,phi,base)
        for b in range(4):
            ix=k!=b;xx=f[ix];rhs=xx.T@(TARGET[z[ix],y[ix,b]]-q[ix,b]);mat=lam*np.eye(D)+xx.T@xx
            for zz in range(4):
                out=proj.effects(b,zz,[1.,2./3.,2.])
                for w,eff in out.items():
                    for yy in range(4):
                        n=st.copy();n.update(phi,base,b,zz,yy,w)
                        np.testing.assert_allclose(n.beta[b],np.linalg.solve(mat+w*np.outer(phi,phi),rhs+w*phi[:,None]*(TARGET[zz,yy]-base[b])),atol=1e-12)
                        act=n.decide(f,q,k)
                        self.assertTrue(np.array_equal(eff[yy],[sum(L.u[np.arange(N),act]-L.u[np.arange(N),before]),sum(act!=before)]))
        np.testing.assert_array_equal(st.beta,s)
    def test_ties_rights_and_sampling(self):
        p=np.zeros((4,4,2));k=np.arange(4);p[np.arange(4),k]=10
        self.assertTrue(np.all(menu(p,k).argmax(1)==0));self.assertEqual(decode(0),(None,0))
        v={b:{1.:[0,0]} for b in (1,2)};self.assertEqual(priority(v,[1,2],0,2,True)[0],2)
        for p in (.25,.5,.75):self.assertEqual(p*(.5/p),.5)
if __name__=='__main__':unittest.main()
