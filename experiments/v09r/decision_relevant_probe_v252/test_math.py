import unittest
from itertools import combinations
import numpy as np
from scipy.special import betainc, betaln
from proposal import (core,frozen,copy_memory,after_all,posterior_moments,build_scores,
                      simulate,plus,menu_weights,MENUS,TS,OS,stabilizer)
from head import correction_batch

def independent_regrets(mem):
    z,wt=np.polynomial.legendre.leggauss(32);z=(z+1)/2;wt=wt/2
    w=mem.prediction()[0];out=np.zeros(len(TS))
    for h,wh in enumerate(w):
        for t,o in ((0,1),(1,0)):
            a=1+mem.s[h,o];b=1+mem.n[h,o]-mem.s[h,o]
            c=1+mem.s[h,t];d=1+mem.n[h,t]-mem.s[h,t]
            density=np.exp((a-1)*np.log(z)+(b-1)*np.log1p(-z)-betaln(a,b))
            r=wt@(density*(z*betainc(c,d,z)-c/(c+d)*betainc(c+1,d,z)))
            out+=wh*((mem.b[TS,h]==t)&(mem.b[OS,h]==o))*r
    return out

class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.m=core.FactorMemory(frozen())
        for a,y in [(0,0),(15,1),(0,1),(15,1),(8,0),(3,1),(0,0),(11,1)]:
            self.m.observe(a,y)
    def test_positive_beta_moments(self):
        self.assertAlmostEqual(plus(1,1,1,1),1/6)
        for v in [(1,3,4,2),(9,2,1,7),(3,5,3,5)]:
            a,b,c,d=v
            self.assertAlmostEqual(plus(*v)-plus(c,d,a,b),a/(a+b)-c/(c+d),places=13)
    def test_disagreement_score_is_actual_posterior_mean_risk_variance(self):
        before=independent_regrets(self.m);mu,rho,per=posterior_moments(self.m)
        for a in (0,3,6,15):
            r=[]
            for y in (0,1):
                m=copy_memory(self.m);m.observe(a,y);r.append(independent_regrets(m))
            p=mu[a]
            np.testing.assert_allclose(p*r[1]+(1-p)*r[0],before,atol=2e-13,rtol=0)
            np.testing.assert_allclose(p*(r[1]-before)**2+(1-p)*(r[0]-before)**2,per[:,a],atol=2e-13,rtol=0)
        self.assertTrue(np.all(rho>0))
    def test_old_uniform_scores_and_dynamic_are_unchanged(self):
        mu,rho,per=posterior_moments(self.m);after=after_all(self.m)
        s=build_scores(mu,rho,per,after,None)
        np.testing.assert_allclose(s["static"],self.m.trial_scores("value"),atol=2e-13,rtol=0)
        got=simulate(self.m,[4,6,13],after,None,np.random.default_rng(724),32,6)
        for j,a in enumerate((6,13),1):
            exp=correction_batch(self.m,4,a,32,6,np.random.default_rng(724))
            np.testing.assert_allclose(got[j],exp,atol=2e-13,rtol=0)
        self.assertEqual(self.m.num_real,8)
    def test_context_applies_to_whole_menu_and_symmetry(self):
        q=menu_weights([2,5]);self.assertAlmostEqual(q.sum(),1)
        self.assertAlmostEqual(q[np.where((MENUS==[2,5]).all(1))[0][0]],.5+1/240)
        n=np.zeros(16,int);s=n.copy();n[0]=n[15]=8;s[0]=2;s[15]=7
        u=stabilizer(n,s,15,None);v=stabilizer(n,s,15,[0,1])
        self.assertTrue(any(i==2 for i in u[:,1]));self.assertFalse(any(i==2 for i in v[:,1]))
if __name__=="__main__":unittest.main()
