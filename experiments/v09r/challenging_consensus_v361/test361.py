import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np
from rfl_challenging_consensus_v361 import H,label,soft,groups,purchase,flips,adapt,equal_count
class TestConsensus(unittest.TestCase):
    def test_opposite_direction_fixed_nominal_goal(self):
        self.assertEqual(label([0,0,0,1,1,1],[-1,0,1,-1,0,1]).tolist(),[-1,0,1,1,0,-1])
    def test_test_worth_buying_but_not_adopting(self):
        P=np.array([[.53,.02,.45],[.1,.6,.3],[.01,.01,.98]])
        picks=purchase([[0,1]],np.zeros(3),np.zeros(3),P[:,2],P[:,2],np.random.default_rng(5))
        self.assertEqual(picks[0]['L'],0);self.assertEqual(flips(np.array([1,1,0],bool),P).tolist(),[False,True,False])
    def test_online_head_changes_only_after_receipt(self):
        h=np.zeros((4,H+1));h[:,0]=1;b=np.zeros((4,3))
        a,_=adapt(h,b,[1,1,1,1],2);rev,_=adapt(h,b,[-1,-1,-1,-1],2)
        self.assertTrue((soft(b+h@a)[:,2]>soft(b+h@rev)[:,2]).all())
        w,_=adapt(h[:0],b[:0],[],2);np.testing.assert_array_equal(w,0.)
    def test_match_never_changes_earlier_disagreements(self):
        co=np.zeros(6,int);g=np.ones(6,int);act=np.array([1,1,1,0,0,0],bool);ok=np.array([0,1,1,0,1,1],bool)
        perm=np.arange(6);pools=groups(co,g,act,ok,perm,8)
        self.assertEqual(pools,[[1,2],[4,5]])
        matched=equal_count(co,g,act,ok,perm,np.array([0,1,0,0,1,0],bool),{'a':np.arange(6.)})
        self.assertEqual(np.flatnonzero(matched['a']).tolist(),[2,5])
if __name__=='__main__':unittest.main()
