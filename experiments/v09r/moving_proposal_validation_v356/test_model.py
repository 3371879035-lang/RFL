import unittest
import numpy as np
import torch
from run356 import practice_book,matching,Calibrator,features,value

class MovingProposalTests(unittest.TestCase):
    def test_roles_never_share_a_label_and_test_current_action(self):
        g=np.array([1,1,1,2,2,2,2])
        origin=np.array([0,0,0,1,1,1,1])
        k=np.full(len(g),0)
        old=np.full(len(g),1)
        proposed=np.array([3,2,3,3,2,2,1])
        rows=practice_book(origin,g,k,old,proposed,np.random.default_rng(9))
        self.assertEqual(sorted(j for r in rows for j in r['members']),list(range(len(g))))
        for r in rows:
            self.assertEqual(sorted(q for q in (r['G'],r['V']) if q is not None),sorted(r['members']))
            self.assertEqual(len({(origin[q],g[q]) for q in r['members']}),1)
            if r['G'] is not None:
                self.assertNotIn(r['alternate'],(k[r['G']],old[r['G']]))
            if r['V'] is not None:
                self.assertEqual(r['checked'],proposed[r['V']])
                self.assertNotEqual(r['uniform'],k[r['V']])

    def test_matching_does_not_cross_origins(self):
        p=np.array([0,1,0,1,1,0])
        take=np.array([True,True,False,True,False,False])
        r=matching(p,take,dict(GM=np.arange(6),EM=-np.arange(6)),np.arange(6)[::-1])
        for q in r.values():
            self.assertEqual((q[p==0].sum(),q[p==1].sum()),(1,2))
        self.assertTrue(r['GM'][5])
        self.assertTrue(r['EM'][0])

    def test_real_labels_can_validate_or_reverse_a_new_move(self):
        n=192
        x=np.zeros((n,90),'f')
        m=np.arange(n)%2+2
        prior=np.tile(np.array([.16,.52,.32],'f'),(n,1))
        y=np.where(m==2,-1,1)
        xx=features(x,m,prior)
        h=Calibrator(173,.002)
        np.testing.assert_allclose(h.predict(xx,prior),prior,atol=1e-7)
        h.fit(xx,prior,y,np.ones(n,'f'),96,64)
        self.assertTrue(np.all(value(h.predict(xx,prior))*y>0.))

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
