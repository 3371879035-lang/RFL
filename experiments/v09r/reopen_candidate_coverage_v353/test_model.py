import unittest
import numpy as np
import torch
from run353 import Learner, ambiguity, expectation, nominate, order_trial
from rfl_reopen_candidate_coverage_v353 import by_action

class CandidateTests(unittest.TestCase):
    def test_nominal_exclusion_and_old_menu(self):
        v = np.array([[0.,1.,2.,9.],[3.,1.,3.,3.]])
        self.assertEqual(nominate(v,np.array([3,1]),np.array([1,2])).tolist(),[2,2])
        self.assertEqual(nominate(v,np.array([3,1]),np.array([1,2]),np.array([2,0])).tolist(),[1,2])

    def test_need_of_trial_is_about_the_direction(self):
        p = np.array([[.0,1.,.0],[.0,.0,1.],[.25,.50,.25],[.5,.0,.5]])
        s = ambiguity(p)
        np.testing.assert_allclose(s[:2],0.)
        self.assertGreater(s[3],s[2])
        self.assertGreater(s[2],0.)

    def test_one_trial_per_arm_and_exact_weights(self):
        rng = np.random.default_rng(11)
        for _ in range(32):
            r = order_trial([.1,.2,.3,.4],2,rng)
            self.assertEqual(r['fav'],3)
            self.assertNotIn(2,(r['A'],r['U']))
            self.assertEqual(r['U'],r['uniform'])
            self.assertEqual(r['A'],r['U'] if r['diffuse'] else r['fav'])
            self.assertEqual(r['w'],.5 if r['A']==3 else 2.)

    def test_action_has_its_observed_consequences(self):
        x = np.zeros((192,90),'f')
        mv = np.arange(len(x))%3
        y = mv-1
        z = by_action(x,mv)
        self.assertFalse(x.any())
        np.testing.assert_array_equal(z[:,76:80].argmax(1),mv)
        n = Learner(73,.002)
        n.learn(x,mv,y,np.ones(len(y),'f'),96,64)
        value = expectation(n.predict(x[:1]))[0]
        self.assertLess(value[0],0.)
        self.assertGreater(value[2],0.)

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
