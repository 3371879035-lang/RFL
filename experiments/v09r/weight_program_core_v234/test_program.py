"""Finite numerical and behavioral checks of the written weights; no fitting."""
import copy
import unittest
import torch
from network import Config, EventMemory, WrittenFeedbackNet, weight_hash


def event(memory, event_id, x, a, y, nxt=None, done=True):
    return memory.observe(event_id, x, a, y, x if nxt is None else nxt, done)


class ProgramTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = WrittenFeedbackNet()
        self.memory = EventMemory(self.net)
        self.x = [0., 0., 0., 0., 0.]

    def test_explicit_weights_independent_of_random_initialization(self):
        torch.manual_seed(7)
        a = WrittenFeedbackNet()
        torch.manual_seed(9901)
        b = WrittenFeedbackNet()
        self.assertEqual(weight_hash(a), weight_hash(b))
        self.assertTrue(all(not p.requires_grad for p in a.parameters()))

    def test_written_difference_is_l1(self):
        x = torch.tensor([[0., 1., -.3, .8, .1], [-.2, .1, 1., 0., 0.]])
        y = torch.tensor([[.2, -.5, .3, -.2, .1]])
        expected = torch.exp(-4*(x[:, None]-y).abs().sum(-1))
        torch.testing.assert_close(self.net.kernel(x, y), expected)

    def test_goal_readout_changes_choice_without_new_experience(self):
        event(self.memory, 'a', self.x, 0, [1., 0.])
        event(self.memory, 'b', self.x, 1, [0., 1.])
        before = weight_hash(self.net)
        self.assertEqual(int(self.net(self.x, [1., 0.], self.memory)['q'].argmax()), 0)
        self.assertEqual(int(self.net(self.x, [0., 1.], self.memory)['q'].argmax()), 1)
        self.assertEqual(before, weight_hash(self.net))
        self.assertEqual(len(self.memory), 2)

    def test_different_conditions_do_not_copy_old_action(self):
        left = [-1., 0., 0., 0., 0.]
        right = [1., 0., 0., 0., 0.]
        event(self.memory, 'left0', left, 0, [1., 0.])
        event(self.memory, 'left1', left, 1, [0., 1.])
        event(self.memory, 'right0', right, 0, [0., 1.])
        event(self.memory, 'right1', right, 1, [1., 0.])
        self.assertEqual(int(self.net(left, [1., 0.], self.memory)['q'].argmax()), 0)
        self.assertEqual(int(self.net(right, [1., 0.], self.memory)['q'].argmax()), 1)

    def test_delayed_result_and_weight_edit_affect_early_action(self):
        root = [0., 0., 0., 0., 0.]
        good = [0., 1., 1., 0., 0.]
        bad = [0., 1., -1., 0., 0.]
        event(self.memory, 'root0', root, 0, [0., 0.], good, False)
        event(self.memory, 'root1', root, 1, [0., 0.], bad, False)
        event(self.memory, 'good', good, 2, [1., 0.])
        event(self.memory, 'bad', bad, 2, [0., 1.])
        full = self.net(root, [1., 0.], self.memory, depth=2)['q']
        short = self.net(root, [1., 0.], self.memory, depth=1)['q']
        self.assertGreater(float(full[0]-full[1]), .5)
        self.assertEqual(float(short[0]-short[1]), 0.)
        edited = copy.deepcopy(self.net)
        with torch.no_grad():
            edited.backup.weight[0, 1] = 0.
        edited_memory = EventMemory.from_rows(edited, self.memory.rows)
        no_link = edited(root, [1., 0.], edited_memory, depth=2)['q']
        torch.testing.assert_close(no_link, short)

    def test_conflicts_do_not_become_a_permanent_ban(self):
        event(self.memory, 'success', self.x, 0, [1., 0.])
        event(self.memory, 'failure', self.x, 0, [0., 1.])
        p = self.net(self.x, [1., 0.], self.memory)
        self.assertGreater(float(p['outcome_disagreement'][0, 0]), 0.)
        self.assertGreater(float(p['probabilities'][0]), .05)
        self.assertEqual(len(self.memory), 2)

    def test_replay_and_lookahead_do_not_add_evidence(self):
        event(self.memory, 'real1', self.x, 0, [1., 0.])
        before = self.net(self.x, [1., 0.], self.memory)
        self.assertFalse(event(self.memory, 'real1', self.x, 0, [1., 0.]))
        for _ in range(3):
            after = self.net(self.x, [1., 0.], self.memory)
        self.assertEqual(len(self.memory), 1)
        torch.testing.assert_close(before['q'], after['q'])
        with self.assertRaises(ValueError):
            event(self.memory, 'real1', self.x, 0, [0., 1.])

    def test_memory_reconstruction_is_behaviorally_identical(self):
        event(self.memory, 'a', self.x, 2, [1., 0.])
        restored = EventMemory.from_rows(self.net, self.memory.rows)
        torch.testing.assert_close(self.net(self.x, [1., 0.], self.memory)['q'],
                                   self.net(self.x, [1., 0.], restored)['q'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
