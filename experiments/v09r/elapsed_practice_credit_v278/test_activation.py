import unittest

from run import confirmation_fact


class WholeResultBoundary(unittest.TestCase):
    def test_a_task_that_ended_before_activation_still_has_a_result(self):
        class NoActivation:
            def relevant(self, raw):
                return raw["point"] is not None
        terminal = dict(chosen=None, req=[False, True])
        diff, got = confirmation_fact(NoActivation(), 1, dict(point=None), terminal, terminal)
        self.assertEqual(diff, [0, 0])
        self.assertIsNone(got)

    def test_a_pair_that_was_not_actually_executed_cannot_supply_feedback(self):
        class DifferentPair:
            pair = (((), False), ((5,), True))
            def relevant(self, raw):
                return True
        a = dict(chosen=[[4], True], req=[False, True])
        b = dict(chosen=[[6], True], req=[True, True])
        diff, got = confirmation_fact(DifferentPair(), 1, dict(point={"atoms": []}), a, b)
        self.assertEqual(diff, [1, 0])
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
