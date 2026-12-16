import unittest
from base364 import *
from rfl_conditional_bundle_credit_v364 import inventory,refits,observable,best,interactions
class ConditionalDeletion(unittest.TestCase):
    def test_deduplicate_entire_singleton_or_pair_waves(self):
        z=np.array([0,1,1,2,2,2]);mask,t=inventory(z)
        self.assertEqual(list(t[:6]),[5,1,1,1,1,1])
        self.assertEqual(len({tuple(np.flatnonzero(v)) for v in mask}),len(mask))
        self.assertEqual(t[np.flatnonzero((mask==np.array([0,1,1,0,0,0])).all(1))[0]],6)
        self.assertEqual(best(np.zeros(len(t)),mask),-1)
    def test_group_disagreement_is_one_action_not_multiple_positive_examples(self):
        h=np.zeros((3,33));h[:,0]=1.;x=np.zeros((3,37),'f');l=np.zeros((3,3));y=np.array([1,1,-1]);w,_=adapt(h,l,y,2)
        hist=dict(h=h,l=l,y=y,x=x,W=w,wave=np.array([0,0,0]));bank=refits(hist,2)
        X,m,ms,which=observable(hist,bank,h[:1],np.zeros(1),x[:1])
        self.assertEqual(X.shape,(1,215));self.assertTrue(which.any());self.assertEqual(len(X),(which.any(1)).sum())
        # Fully kept or omitted refits have the same action space, even when attributions interact.
        B={'kind':np.array([1,1,2]),'mask':np.array([[1,0],[0,1],[1,1]])}
        a=interactions(B,np.array([[-.1,-.1,.1]]),np.array([-.3]),np.array([1]))
        self.assertEqual((a['both_singles_stay_pair_moves'],a['nonadditive'],a['pair_only_better_than_full']),(1,1,1))
if __name__=='__main__':unittest.main()
