import unittest
import numpy as np
import torch
from run348 import features,matched,trials,C
from rfl_reached_feedback_scope_v348 import select_inputs,Learner,rank_tests,update_book,dist

class Mechanics(unittest.TestCase):
    def test_information_views_mask_only_the_intended_slots(self):
        p=[0,3,2,4,7,1,7,3,3];q=[2,4,2,2,4,1,4,1,3]
        r=features(p,2,q,2,[[2,2,1,0,0],[1,1,0,0,0]])[None]
        h=np.ones((1,48),'f');O,S,H=[select_inputs(r,h,k) for k in 'OSH']
        self.assertEqual(H.shape,(1,90));self.assertTrue((O[:,15:42]==0).all());self.assertTrue((S[:,26:42]==0).all())
        np.testing.assert_array_equal(O[:,:15],H[:,:15]);np.testing.assert_array_equal(S[:,:26],H[:,:26]);np.testing.assert_array_equal(O[:,42:],H[:,42:])
    def test_revisiting_known_conflicts_and_exact_equal_budget(self):
        book=np.zeros((4,4,4,2,2),int);z=np.array([2,2]);k=np.array([2,2]);outs=np.full((2,4),-1);outs[:,0]=[3,0]
        update_book(book,k,z,outs);np.testing.assert_array_equal(book[2,0,2,0],[1,1])
        r=np.full((2,4,4),.7);d=np.full((2,4,4,3),1/3);tab=(np.empty((2,4)),r,d)
        menu,v=rank_tests(tab,tab,book,[0,1],2,2)
        for n in range(5):
            _,blind,fav,pick,w=trials(menu,v,np.random.default_rng(n))
            self.assertEqual(menu[fav['A']][1],0)
            self.assertEqual(w['A'],(1/len(menu))/(C['active_blind']/len(menu)+(.5 if pick['A']==fav['A'] else 0.)))
        g=list(matched([2,2,2,2],[2,2,3,2],[None,None,None,1],np.random.default_rng(2)));self.assertEqual(len(g),1);self.assertEqual(set(g[0][1]),{0,1})
    def test_small_fit_no_labels_for_unbought_branches(self):
        torch.set_num_threads(1)
        r=np.random.default_rng(5);x=r.normal(size=(40,42)).astype('f');h=r.normal(size=(40,48)).astype('f');p0=np.zeros((40,4),'f')
        z=r.integers(4,size=40);k=r.integers(4,size=40);y=np.full((40,4),-1)
        y[np.arange(40),(k+1)%4]=r.integers(4,size=40)
        n=Learner('H',1,.002);n.add(x,h,p0,z,y,(y>=0).astype(float));self.assertGreater(n.fit(3,16),0)
        p,fr,d=n.tables(x,h,p0);np.testing.assert_allclose(dist(fr,d).sum(-1),1.,atol=1e-6)
        self.assertEqual(len(n.choices(x,h,p0,k)),40)
if __name__=='__main__':unittest.main()
