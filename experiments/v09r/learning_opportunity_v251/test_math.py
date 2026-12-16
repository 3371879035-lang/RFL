import unittest
from itertools import combinations
import numpy as np
from ancestor import frozen,core,copy_memory
from head import candidates,read_after,correction_batch,RANK,LearningOpportunity

class TestOpportunity(unittest.TestCase):
    def setUp(self):
        self.net=frozen(); self.m=core.FactorMemory(self.net)
        for a,y in [(0,0),(15,1),(0,0),(15,0),(15,1),(15,1),(8,1),(0,1)]:
            self.m.observe(a,y)

    def test_analytic_static_matches_enumerated_menus(self):
        g,b,d0,ds=candidates(self.m,.7,.3)
        w,p,mu=self.m.prediction()
        after=read_after(self.m,g,b)
        def avg(v):return np.mean([max(v[i],v[j]) for i,j in combinations(range(16),2)])
        q=[mu[a]+32*((1-mu[a])*avg(after[i,0])+mu[a]*avg(after[i,1])) for i,a in enumerate((g,b))]
        self.assertAlmostEqual(ds,q[1]-q[0],places=12)
        self.assertEqual(self.m.num_real,8)

    def test_one_future_action_cannot_use_its_own_outcome(self):
        g,b,*_=candidates(self.m,.4,.5)
        r=correction_batch(self.m,g,b,128,1,np.random.default_rng(31))
        np.testing.assert_array_equal(r,0)

    def test_two_step_mc_against_exact_bayes_tree(self):
        def L(m):return np.sort(m.prediction()[2])@RANK
        def after_one(m,a,fun):
            p=m.prediction()[2][a]; out=0.
            for y,mass in ((0,1-p),(1,p)):
                n=copy_memory(m);n.observe(a,y);out+=mass*fun(n)
            return out
        def final_change(m):
            mu=m.prediction()[2]; chance=np.zeros(16); z=np.round(mu,12)
            for i,j in combinations(range(16),2):
                if z[i]==z[j]:chance[[i,j]]+=.5/120.
                else: chance[i if z[i]>z[j] else j]+=1/120.
            return sum(mass*after_one(m,a,L) for a,mass in enumerate(chance) if mass)-L(m)
        g,b,*_=candidates(self.m,.4,.5)
        exact=after_one(self.m,b,final_change)-after_one(self.m,g,final_change)
        estimates=np.concatenate([correction_batch(self.m,g,b,1024,2,np.random.default_rng(933+i)) for i in range(12)])
        self.assertLess(abs(exact-estimates.mean()),4*estimates.std()/np.sqrt(len(estimates))+.001)

    def test_imagined_learning_never_writes_real_facts(self):
        state=[x.copy() for x in (self.m.n,self.m.s,self.m.logw)]
        head=LearningOpportunity(self.net)
        head(self.m,.2,.8,[np.random.default_rng(10),np.random.default_rng(11)],32,5)
        for x,b in zip((self.m.n,self.m.s,self.m.logw),state):np.testing.assert_array_equal(x,b)
        self.assertEqual(self.m.num_real,8)
        self.assertFalse(any(p.requires_grad for p in head.parameters()))
if __name__=="__main__":unittest.main()
