from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from rfl_practice import Boundary, FeedbackHead, Policy, discover, information, relation, response, value
from rfl_practice.loop import Case, Receipt, validate


class HeadTests(unittest.TestCase):
    def test_sign_and_real_count_separation(self):
        self.assertEqual([relation(0, 3), relation(3, 1), relation(1, 2)], [1, -1, 2])
        b = FeedbackHead(2)
        b.observed((1,), (), 1, (0,))
        b.compared((1,), (), (0,), 1, 3, (0,))
        n, m = b.forecast((1,), (), (0,))
        self.assertEqual(n, (0, 1, 0, 0))
        self.assertEqual(m[1], (0, 0, 0, 1))
        self.assertEqual(b.forecast((1,), (0,), ())[0], (0,)*4)

    def test_alternative_scope_is_learned_from_opposition(self):
        # Relevant coordinate is second; use multiple observed separated values.
        left = [((j % 3, 4+j%2), 1, 3) for j in range(8)]
        right = [((j % 3, 12+j%2), 3, 1) for j in range(8)]
        self.assertIsNone(discover(left))
        self.assertEqual(discover(left+right), Boundary(1, 17))

    def test_update_can_withdraw_old_rule(self):
        b = FeedbackHead(2, split=False)
        for _ in range(9):
            b.observed((0,), (), 1, ())
            key, _, _ = b.compared((0,), (), (2,), 1, 3, (2,))
        old = b.propose(Policy(), {key})
        self.assertEqual(old.choose((0,), ()), (2,))
        for _ in range(100):
            b.observed((0,), (), 3, ())
            b.compared((0,), (), (2,), 3, 1, (2,))
        new = b.propose(old, {key})
        self.assertEqual(old.choose((0,), ()), (2,))
        self.assertEqual(new.choose((0,), ()), ())

    def test_information_uses_outcome_mass_not_fake_observations(self):
        n = (0, 1, 0, 8)
        m = ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 5, 0, 0))
        self.assertLess(value(n, m), 0)
        self.assertGreater(information(n, m), 0)
        self.assertAlmostEqual(sum(response(m)[1]), 1)
        self.assertEqual(m[3], (0, 5, 0, 0))

    def test_complete_fresh_trial_vetoes_tradeoff_and_never_writes(self):
        class Example:
            def run(self, case, plan):
                return Receipt((3, 2)[case.id] if plan else 1, (), ("did it",))
        b = FeedbackHead(2)
        for _ in range(9):
            b.observed((0,), (), 1, ())
            key, *_ = b.compared((0,), (), (0,), 1, 3, (0,))
        old = Policy()
        new = b.propose(old, {key})
        log = []
        val = validate(Example(), log, (Case(0, (0,), (), 1), Case(1, (0,), (), 1)),
                       old, new, old, old)
        self.assertEqual(len(log), 4)
        self.assertEqual((val["gains"], val["losses"], val["kept"]), (1, 1, False))
        self.assertEqual(len(b.pairs[key]), 9)


if __name__ == "__main__":
    unittest.main()
