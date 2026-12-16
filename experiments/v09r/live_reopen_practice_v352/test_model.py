import unittest
from types import SimpleNamespace
import numpy as np
import torch
from run352 import Learner, inputs, match, receipt, score

def context(n):
    return (np.ones((n,42),'f'),np.ones((n,48),'f'),np.ones(n,int),
        np.full(n,2,int),np.arange(n)%2,np.array([[1,2,3,0,1]]*n))

class ReopenTests(unittest.TestCase):
    def test_same_context_only_views_change(self):
        data = context(4)
        h,x,l = [inputs(*data,v) for v in 'HXL']
        self.assertEqual(l.shape,(4,90))
        np.testing.assert_array_equal(h[:,:15],l[:,:15])
        np.testing.assert_array_equal(h[:,26:82],l[:,26:82])
        self.assertFalse(h[:,15:26].any())
        np.testing.assert_array_equal(x[:,:82],l[:,:82])
        self.assertFalse(x[:,82:].any())
        self.assertTrue(l[:,82:].any())

    def test_receipt_records_executed_not_suggested(self):
        s = SimpleNamespace(at=SimpleNamespace(x=[0,5],action=2,base=0),made=1,heat=7,
                            damaged=True,missed=False,hidden=-123)
        self.assertEqual(receipt(s),(2,1,2,1,0))

    def test_same_counts_only_authorized(self):
        c = np.array([-1,0,0,0,1,1,1,1,1])
        take = np.array([False,True,False,False,True,True,False,False,False])
        r = match(c,take,{a:np.arange(len(c)) for a in 'HXL'},.25,np.arange(len(c))[::-1])
        for a in ('Hmatch','Xmatch','R'):
            self.assertFalse(r[a][0])
            self.assertEqual((r[a][c==0].sum(),r[a][c==1].sum()),(1,2))
        for a in ('H12','X12','L12','R12'):
            self.assertEqual((r[a][c==0].sum(),r[a][c==1].sum()),(0,1))

    def test_real_feedback_can_learn_opposite_calls_for_the_same_context(self):
        n = 128
        obs,hidden,g,b,c,f = context(n)
        obs[:]=0
        c[:]=1
        f[1::2,0]=2
        f[1::2,2]=-3
        y = np.where(f[:,0]==1,1,-1)
        l = Learner(11,.002)
        live = inputs(obs,hidden,g,b,c,f,'L')
        mask = inputs(obs,hidden,g,b,c,f,'X')
        np.testing.assert_array_equal(mask[0],mask[1])
        l.learn(live,y,96,64)
        self.assertTrue(np.all(score(l.predict(live))*y>0.))

if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
