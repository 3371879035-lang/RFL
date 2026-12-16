import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np
from rfl_practice_value_of_declines_v358 import Memory,partition,credits,matched

class Theory(unittest.TestCase):
    def test_response_is_batch_ridge(self):
        rng=np.random.default_rng(23);x=rng.normal(size=(20,4));y=rng.normal(size=20)
        w=rng.uniform(.1,2.,20);m=Memory(4,3)
        for i in range(20):m.add(x[i],y[i],w[i])
        np.testing.assert_allclose(m.theta,np.linalg.solve(x.T@(w[:,None]*x)+3*np.eye(4),x.T@(w*y)),atol=1e-12)
    def test_credit_can_reward_evidence_against_acting(self):
        d=[[1,0,0],[0,0,1],[0,1,0]]
        u=np.array([-1,1,1])
        c=credits(d,u)
        np.testing.assert_array_equal(c,[2,0]); self.assertEqual(c.sum(),(np.array(d[-1])-d[0])@u)
        np.testing.assert_array_equal(credits(d,-u),-c)
    def test_same_refusals_and_matched_budget(self):
        rng=np.random.default_rng(2);n=52;j=np.arange(n);g=1+j%2;co=(j//2)%2
        m={a:(np.sin(j+k)-.8) for k,a in enumerate('LHU')}
        pr,b=partition(co,g,m,-j,rng,4)
        pool={i for r in b for i in r['group']}
        self.assertEqual(pool,{i for i in j if i not in pr and all(v[i]<=0 for v in m.values())})
        for r in b:
            self.assertTrue(all(i in r['group'] for i in r['take'].values()))
            self.assertEqual(r['favorite']['L'],min(r['group']))
        z=j%3==0;t=j%5==0;h=matched(co,g,z,t,{'U':m['U']},rng.permutation(n))['U']
        for c in (0,1):
            for k in (1,2):
                for a in (True,False):
                    ix=(co==c)&(g==k)&(z==a)
                    self.assertEqual(t[ix].sum(),h[ix].sum())
if __name__=='__main__':unittest.main()
