import math
import unittest
import torch
from adaptive import AdaptiveMemory, AdaptiveWrittenNet, baseline, weight_hash


class ProgramTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = AdaptiveWrittenNet()
        self.memory = AdaptiveMemory(self.net)
        self.x = [0., 0., 0., 0., 0.]

    def test_explicit_program_has_no_random_remainder(self):
        torch.manual_seed(9)
        a = AdaptiveWrittenNet()
        torch.manual_seed(71)
        b = AdaptiveWrittenNet()
        self.assertEqual(weight_hash(a), weight_hash(b))
        self.assertTrue(all(not p.requires_grad for p in a.parameters()))

    def test_allocation_is_kl_objective_solution(self):
        losses = torch.linspace(.02, .5, self.net.experts)
        for mode in ('adaptive', 'scope_only', 'age_only'):
            w = self.net.allocation(losses, mode)
            live = w > 0
            stationarity = losses[live]+torch.log(w[live]) / self.net.eta
            torch.testing.assert_close(stationarity, stationarity.mean().expand_as(stationarity), atol=1e-6, rtol=1e-6)
            self.assertAlmostEqual(float(w.sum()), 1., places=6)

    def test_real_error_changes_state_not_parameters(self):
        p = self.net(self.x, [1., 0.], self.memory)
        before = weight_hash(self.net)
        # An empty-memory forecast is zero, not the as-yet-unseen outcome.
        torch.testing.assert_close(p['expert_mean'], torch.zeros_like(p['expert_mean']))
        self.memory.observe('event', self.x, 0, [1., 0.], self.x, True, p)
        expected = .5*(1-math.exp(-1/12))
        torch.testing.assert_close(self.memory.losses, torch.full_like(self.memory.losses, expected))
        self.assertEqual(weight_hash(self.net), before)
        recorded = self.memory.losses.clone()
        self.assertFalse(self.memory.observe('event', self.x, 0, [1., 0.], self.x, True, p))
        torch.testing.assert_close(self.memory.losses, recorded)

    def test_error_can_restore_a_previously_downweighted_reference(self):
        losses = torch.zeros(self.net.experts)
        errors = torch.ones_like(losses)
        errors[0] = 0.
        for _ in range(36):
            losses = self.net.error_filter(torch.stack((losses, errors), -1)).flatten()
        first = self.net.allocation(losses, 'adaptive')
        errors = 1-errors
        for _ in range(72):
            losses = self.net.error_filter(torch.stack((losses, errors), -1)).flatten()
        second = self.net.allocation(losses, 'adaptive')
        self.assertGreater(float(first[0]), .99)
        self.assertLess(float(second[0]), .01)
        self.assertGreater(float(second[1]), float(first[1]))

    def test_single_reference_reproduces_v234_forward(self):
        old_net = baseline.WrittenFeedbackNet()
        old_memory = baseline.EventMemory(old_net)
        records = [
            ([0.,0.,0.,0.,0.],0,[0.,0.],[0.,1.,1.,0.,0.],False),
            ([0.,1.,1.,0.,0.],2,[1.,0.],[0.,2.,1.,0.,0.],True),
            ([0.,0.,0.,0.,0.],1,[0.,0.],[0.,1.,-1.,0.,0.],False),
            ([0.,1.,-1.,0.,0.],2,[0.,1.],[0.,2.,-1.,0.,0.],True),
            ([1.,0.,0.,.1,-.1],1,[1.,0.],[1.,1.,0.,.1,-.1],True),
        ]
        for index, (x, a, y, nxt, done) in enumerate(records):
            old = old_net(x, [1.,0.], old_memory)
            new = self.net(x, [1.,0.], self.memory, 'single_v234')
            for field in ('q', 'probabilities', 'outcome_mean', 'unknown_mass'):
                torch.testing.assert_close(old[field], new[field], atol=3e-6, rtol=3e-6)
            old_memory.observe(str(index), x, a, y, nxt, done)
            self.memory.observe(str(index), x, a, y, nxt, done, new)
        for goal in ([1.,0.],[0.,1.]):
            torch.testing.assert_close(old_net(self.x, goal, old_memory)['q'],
                                       self.net(self.x, goal, self.memory, 'single_v234')['q'], atol=3e-6, rtol=3e-6)

    def test_pooled_factual_mean_matches_expert_mixture(self):
        for i, (x, a, y) in enumerate([([-1.,0.,0.,0.,0.],0,[1.,0.]),([1.,0.,0.,0.,0.],0,[0.,1.]),(self.x,1,[1.,0.])]):
            p = self.net(x, [1.,0.], self.memory)
            self.memory.observe(str(i), x, a, y, x, True, p)
        p = self.net(self.x, [1.,0.], self.memory)
        expected = torch.einsum('k,kaf->af', p['allocation'], p['expert_mean'])
        torch.testing.assert_close(p['outcome_mean'], expected)
        self.assertEqual(len(self.memory), 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
