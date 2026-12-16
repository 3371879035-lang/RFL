import unittest
import numpy as np
import torch
from run354 import Learner, features, make_pairs, match, net_value

class OwnTrialTests(unittest.TestCase):
    def test_preference_follows_updated_judgment_and_keeps_budget(self):
        n = np.array([0,0,1])
        g = np.array([1,1,2])
        a = np.array([0,1,3])
        z = np.array([[.15,.50,.35],[.35,.50,.15],[.10,.80,.10]],dtype='f')
        w = z[[1,0,2]]
        rng = np.random.default_rng(17)
        rows = make_pairs(n,g,a,w,z,rng)
        x,s = rows
        self.assertEqual((x['frozen'],x['favorite']),(0,1))
        self.assertEqual(len(set(x['sites'])),2)
        self.assertEqual(x['w'],2/3 if x['F']==1 else 2.)
        self.assertEqual(x['moveF'],a[x['F']])
        self.assertEqual(x['moveU'],a[x['U']])
        self.assertEqual((s['U'],s['F'],s['w']),(2,2,1.))

    def test_initial_is_prior_and_real_labels_can_correct_both_directions(self):
        x = np.zeros((160,90),'f')
        x[::2,1]=1
        x[1::2,1]=-1
        a = np.arange(len(x))%4
        prob = np.array([[.12,.60,.28] if j%2==0 else [.27,.62,.11] for j in range(len(x))],dtype='f')
        y = np.where(np.arange(len(x))%2==0,-1,1)
        z = features(x,a,prob)
        self.assertEqual(z.shape,(160,93))
        np.testing.assert_array_equal(z[:,76:80].argmax(1),a)
        self.assertFalse(x[:,76:80].any())
        m=Learner(73,.002)
        np.testing.assert_allclose(m.predict(z,prob),prob,atol=1e-7)
        m.fit(z,prob,y,np.ones(len(y),'f'),96,64)
        self.assertTrue(np.all(net_value(m.predict(z,prob))*y>0.))

    def test_matched_action_count_uses_only_same_cohort(self):
        g = np.array([0,0,0,1,1,1,1])
        f = np.array([False,True,False,True,True,False,False])
        r = match(g,f,dict(Z=np.arange(7),U=-np.arange(7)),np.arange(7)[::-1])
        for a in r.values():
            self.assertEqual((a[g==0].sum(),a[g==1].sum()),(1,2))
        self.assertTrue(r['UM'][0])
        self.assertTrue(r['ZM'][2])

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
