import copy
from itertools import combinations
import unittest
import numpy as np
from program import FactorMemory, FactorNet, contrasts, MASKS, top_guesses, BITS


class TestMath(unittest.TestCase):
    def setUp(self):
        self.mem=FactorMemory(FactorNet())

    def test_encodings(self):
        correct=np.column_stack([np.zeros(16),BITS]+[(BITS[:,i]==v)&(BITS[:,j]==z)
            for i,j in combinations(range(4),2) for v in range(2) for z in range(2)])
        np.testing.assert_array_equal(self.mem.b,correct)
        self.assertEqual(len(set(tuple(c) for c in correct.T)),29)

    def test_passive_history_cannot_tell_four_positions_apart(self):
        for a,y in [(0,0),(15,1),(15,1),(0,0)]*4:
            self.mem.observe(a,y)
        w,p,m=self.mem.prediction()
        np.testing.assert_allclose(w[1:5],w[1])
        np.testing.assert_allclose(m[[1,2,4,8]],m[1])
        self.assertEqual(self.mem.num_real,16)
        self.assertGreater(self.mem.trial_scores("info").max(),0)

    def test_double_and_single_edits(self):
        both=np.array([.2 if (a&3)!=3 else .9 for a in range(16)])
        either=np.array([.2 if (a&3)==0 else .9 for a in range(16)])
        self.assertEqual([MASKS[k] for k in top_guesses(contrasts(both,0),range(10))],[3])
        self.assertEqual([MASKS[k] for k in top_guesses(contrasts(either,0),range(10))],[1,2])
        self.assertEqual(top_guesses(contrasts(np.full(16,.5),0),range(10)),[])

    def test_trial_value_matches_literal_counterfactual_without_writing(self):
        for a,y in [(3,0),(12,1),(3,1),(1,0)]: self.mem.observe(a,y)
        w,p,m=self.mem.prediction()
        def menuval(v): return np.mean([max(v[i],v[j]) for i,j in combinations(range(16),2)])
        got=self.mem.trial_scores("value")
        for a in [1,3,5,12]:
            expected=0.
            for y,py in [(0,1-m[a]),(1,m[a])]:
                other=copy.deepcopy(self.mem)
                other.observe(a,y)
                expected+=py*menuval(other.prediction()[2])
            self.assertAlmostEqual(got[a],m[a]+32*(expected-menuval(m)),places=12)
        self.assertEqual(self.mem.num_real,4)
        np.testing.assert_array_equal(self.mem.n.sum(1),np.full(29,4))


if __name__=="__main__":
    unittest.main()
