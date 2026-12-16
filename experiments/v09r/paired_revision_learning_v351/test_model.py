"""Check orientation, structural support, and the hypothesis the loss can see."""
import unittest
import numpy as np
import torch
from run351 import Learner, joint_prior, pair_input, value
from rfl_paired_revision_learning_v351 import delta_prob, distribution, likelihood

class PairTests(unittest.TestCase):
    def test_real_contrast_orientation_and_pass(self):
        anchor = np.zeros((2, 9), dtype='f')
        anchor[:, 6] = 1.  # Primary safely helped.
        reply = np.zeros((2, 4, 9, 3), dtype='f')
        reply[..., 0] = 1.  # Alternative lost an existing result.
        inc = np.array([True, False])
        p = joint_prior(anchor, reply, np.array([1, 3]), inc)
        np.testing.assert_allclose(value(p), [-2, -1], atol=1e-6)
        self.assertEqual(delta_prob(p).argmax(1).tolist(), [0, 1])
        q = distribution(torch.ones((2, 9)), torch.from_numpy(p)).numpy()
        self.assertEqual(float(q[1, :3].sum()+q[1, 6:].sum()), 0.)
        np.testing.assert_allclose(q, p, atol=1e-7)

    def test_matched_pair_can_reveal_what_marginals_cannot(self):
        a = torch.tensor([[.4, 0, .1, 0, 0, 0, .1, 0, .4]])
        b = torch.tensor([[.1, 0, .4, 0, 0, 0, .4, 0, .1]])
        y = torch.tensor([-1])
        mask = torch.tensor([True])
        self.assertEqual(likelihood('M', a, y, y, mask), likelihood('M', b, y, y, mask))
        self.assertLess(likelihood('D', a, y, y, mask), likelihood('D', b, y, y, mask))
        self.assertLess(likelihood('J', a, y, y, mask), likelihood('J', b, y, y, mask))

    def test_counterexamples_can_reverse_the_same_prior_both_ways(self):
        # Two contexts, same initial preference, opposite actual effects.
        n = 128
        x = np.zeros((n, 100), 'f')
        x[::2, 0] = 1.
        x[1::2, 0] = -1.
        a = np.ones(n, dtype=bool)
        p = np.full((n, 9), 1/9, dtype='f')
        z = pair_input(x, np.ones(n, dtype=int), a, p)
        yc = x[:, 0].astype(int)
        yi = -yc
        for k in ('D', 'M', 'J'):
            net = Learner(k, 1234, .002)
            np.testing.assert_allclose(value(net.predict(z, p)), 0., atol=1e-7)
            net.learn(z, p, yi, yc, a, 32, 64)
            self.assertTrue(np.all(value(net.predict(z, p))*yc > 0.))

if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
