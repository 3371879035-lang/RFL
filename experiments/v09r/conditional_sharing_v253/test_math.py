import math,unittest
from itertools import combinations
import numpy as np
from network import make,partitions,genuine,predictive_applicability,copy_memory,core

class MathTests(unittest.TestCase):
    def test_full_encoder(self):
        pats=[p for p in partitions() if genuine(p)]
        self.assertEqual(len(pats),12); self.assertEqual([sum(max(p)==k for p in pats) for k in (1,2,3)],[5,6,1])
        for name,pp in [("independent_cells",[(0,1,2,3)]),("learn_sharing",pats)]:
            net,m=make(name)
            self.assertEqual(sum(p.numel() for p in net.parameters()),145)
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
            a=5
            for i,j in combinations(range(4),2):
                for pat in pp:
                    self.assertEqual(m.b[:,a].tolist(),[pat[2*((q>>i)&1)+((q>>j)&1)] for q in range(16)]);a+=1
            np.testing.assert_allclose(net.prior.numpy()[:5].sum(),2/3)
    def test_structural_gap(self):
        table=[(a^(a>>1))&1 for a in range(16)]
        cells=np.equal.outer(table,table)
        for name,same,finer in [("old",False,False),("independent_cells",False,True),("learn_sharing",True,True)]:
            _,m=make(name)
            eq=m.b[:,None,:]==m.b[None,:,:]
            self.assertEqual(bool(np.any(np.all(eq==cells[:,:,None],axis=(0,1)))),same)
            self.assertEqual(bool(np.any(np.all(~eq|cells[:,:,None],axis=(0,1)))),finer)
    def test_count_once_and_posterior(self):
        for name in ("old","independent_cells","learn_sharing"):
            net,m=make(name);past=[(0,0),(0,1),(1,0),(2,1),(4,1),(12,0),(15,1),(1,0)]
            for a,y in past:m.observe(a,y)
            prior=net.prior.numpy();w,_,mu=m.prediction();v=[]
            for h,p in enumerate(prior):
                z=math.log(p)
                for g in set(m.b[:,h]):
                    ys=[y for a,y in past if m.b[a,h]==g]; s=sum(ys)
                    z+=math.lgamma(1+s)+math.lgamma(1+len(ys)-s)-math.lgamma(2+len(ys))
                v.append(z)
            v=np.exp(v-np.max(v));np.testing.assert_allclose(w,v/v.sum())
            a=predictive_applicability(m);np.testing.assert_allclose(a.T,a);np.testing.assert_allclose(np.diag(a),1.)
            c=copy_memory(m);c.observe(4,0)
            self.assertTrue(np.all(m.n.sum(axis=1)==len(past))); self.assertEqual(m.num_real,len(past));self.assertEqual(c.num_real,len(past)+1)
            self.assertEqual(mu.shape,(16,))
if __name__=="__main__":unittest.main(verbosity=2)
