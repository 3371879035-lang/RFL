import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np
from rfl_conditional_replacement_v357 import Ranker,pick,purchases,same_switches

class Behavior(unittest.TestCase):
    def test_opposite_contexts_and_no_vote_from_ties(self):
        x=np.zeros((80,31),'f');x[:40,0]=1;x[40:,0]=-1;x[:,-1]=1
        p=np.zeros((80,4),'f');a=np.zeros(80,int);b=a+1
        m=Ranker(.03,4)
        np.testing.assert_array_equal(pick(m.predict(x,p,p),a,b),a)
        self.assertEqual(m.observe(x,p,p,a,b,a,a,12)['steps'],0)
        ya=np.where(x[:,0]<0,1,0);yb=1-ya
        self.assertEqual(m.observe(x,p,p,a,b,ya,yb,30)['new'],80)
        z=m.predict(x,p,p)
        np.testing.assert_array_equal(pick(z,a,b),yb)
        np.testing.assert_array_equal(pick(z,b,a),yb)

    def test_purchase_is_legal_and_adaptive(self):
        rng=np.random.default_rng(10)
        a=np.zeros(600,int);b=np.ones(600,int);n=b+1
        rows=purchases(a,b,n,b,a,rng)
        self.assertTrue(any(r==['check',2,1] for r in rows))
        self.assertTrue(any(r==['check',3,0] for r in rows))
        self.assertTrue(all(r[1] in (1,3) for r in rows if r[0]=='pair'))
        self.assertTrue(all(r[0]!='pair' for r in purchases(a,a,n,a,a,rng)))

    def test_same_frequency_not_answers(self):
        a=np.zeros(12,int);b=a+1;co=np.arange(12)%2;g=np.where(np.arange(12)%3,1,2)
        t=(np.arange(12)<4).astype(int)
        w=same_switches(a,b,t,co,g,np.arange(11,-1,-1))
        for e in (0,1):
            for h in (1,2):
                m=(co==e)&(g==h)
                self.assertEqual(w[m].sum(),t[m].sum())
        self.assertFalse(np.array_equal(w,t))

if __name__=='__main__':
    unittest.main()
