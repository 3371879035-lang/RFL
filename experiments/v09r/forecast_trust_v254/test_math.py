import unittest,math
import numpy as np
from numpy.polynomial.legendre import leggauss
from trust_net import TrustNet,EvidenceMemory,scored_update,beta_means,core,v253
class MathematicalChecks(unittest.TestCase):
    def setUp(self):
        self.net=TrustNet();self.m=EvidenceMemory(self.net)
    def add(self,a,y):
        p,_=self.m.predict([a]);self.m.observe(a,y,p[0])
    def test_disjoint_evidence_and_link(self):
        past=[(1,1),(0,1),(1,0),(3,1),(1,1),(4,0),(7,0),(3,1),(0,1),(15,0),(1,1)]
        for a,y in past:self.add(a,y)
        for a in range(16):
            f,_=self.m.predict([a]); t,d,j,l,g,b=f[0]
            left=v253.CellMemory(self.net.structure)
            for q,y in past:
                if q!=a:left.observe(q,y)
            self.assertAlmostEqual(t,left.prediction()[2][a]);local=[y for q,y in past if q==a]
            self.assertAlmostEqual(d,(1+sum(local))/(2+len(local)))
            odds=1.;s=0
            for i,y in enumerate(local):
                p=left.prediction()[2][a];direct=(1+s)/(2+i)
                odds*=p/direct if y else (1-p)/(1-direct)
                left.observe(a,y);s+=y
            self.assertAlmostEqual(b,odds/(1+odds));self.assertAlmostEqual(j,left.prediction()[2][a])
    def test_sign_and_integral(self):
        x,w=leggauss(36);x=(x+1)/2;w=w/2
        q=np.ones(1);m=.5
        for lt,ld in [(0.85,.25),(.12,.8),(.3,.3),(.35,.75),(.89,.2)]*4:
            old=m;v=w@((x-old)**2)
            q,m=scored_update(q,lt,ld);w=w*(x*lt+(1-x)*ld);w/=w.sum()
            self.assertAlmostEqual(m,w@x);self.assertAlmostEqual(m-old,v*(lt-ld)/(old*lt+(1-old)*ld))
    def test_score_precedes_outcome(self):
        for a,y in [(0,1),(0,1),(0,1),(15,0),(7,0)]:self.add(a,y)
        f,h=self.m.predict([0,1]);t,d,j,l,g,b=f[0]
        self.assertGreater(d,t);self.assertAlmostEqual(h[0,4],d+l*(t-d))
        one=self.m.fork();two=self.m.fork();one.observe(0,1,f[0]);two.observe(0,0,f[0])
        self.assertLess(one.lmean[0],l);self.assertGreater(two.lmean[0],l)
        self.assertEqual(one.lmean[1],self.m.lmean[1]);self.assertEqual(self.m.n[0],3)
        self.assertFalse(any(p.requires_grad for p in self.net.parameters()))
        self.assertEqual(sum(p.numel() for p in self.net.parameters()),145)
if __name__=="__main__":unittest.main(verbosity=2)
