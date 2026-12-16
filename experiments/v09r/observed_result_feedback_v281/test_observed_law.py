from copy import deepcopy
from unittest import TestCase, main

from observed_law import OutcomeLaw, code, predict, project, relation
from run_trial import partitions


A, B = ((), True), ((5,), True)


def receipts(entries):
    return [dict(id=str(i), programs=(A, B), x=x, req=(u, v)) for i, (x, u, v) in enumerate(entries)]


class OutcomeTruth(TestCase):
    def test_all_four_outcomes_consistent_with_known_pair(self):
        f = OutcomeLaw((A, B), [], [(0,)], partitions)
        for n in range(4):
            for m in (False, True):
                a = f.read((0,), False, n, m, 75)
                self.assertAlmostEqual(sum(a["absolute"]), 1.)
                self.assertEqual(a["relative"], project(a["absolute"], n))
                for i, p in enumerate(a["relative"]):
                    self.assertEqual(p > 0., i in {relation(n, x) for x in range(4)})
        self.assertEqual(f.read((0,), False, 0, True, 75)["relative"], [0., .25, .75, 0.])

    def test_real_pairs_can_support_dependence_instead_of_using_fixed_rule(self):
        q = receipts([((1,), (True, False), (False, False)),
                      ((1,), (False, True), (True, True))] * 20)
        model = OutcomeLaw((A, B), q, [(1,)], partitions)
        bad = model.read((1,), False, 1, True, 100)
        good = model.read((1,), False, 2, True, 100)
        self.assertGreater(bad["absolute"][0], .94)
        self.assertGreater(good["absolute"][3], .94)
        self.assertGreater(good["conditional_mass"], .9)
        self.assertEqual(model.read((1,), False, 1, False, 100)["absolute"],
                         model.read((1,), False, 2, False, 100)["absolute"])

    def test_independent_reality_does_not_force_dependence(self):
        outcomes = [(bool(i & 1), bool(i & 2)) for i in range(4)]
        q = receipts([((0,), a, b) for a in outcomes for b in outcomes] * 4)
        m = OutcomeLaw((A, B), q, [(0,)], partitions).read((0,), False, 3, True, 20)
        self.assertLess(m["conditional_mass"], .1)
        self.assertEqual([round(x, 12) for x in m["absolute"]], [.25] * 4)

    def test_turning_the_question_around_uses_transposed_actual_pairs(self):
        n = tuple((i * i + 3) % 7 for i in range(16))
        tr = tuple(n[j * 4 + i] for i in range(4) for j in range(4))
        for c in range(4):
            for joint in (True, False):
                self.assertEqual(predict(n, joint, True, c), predict(tr, joint, False, c))

    def test_read_time_hypotheses_do_not_become_executed_receipts(self):
        r = receipts([((0, 3), (False, True), (True, True))])
        before = deepcopy(r)
        m = OutcomeLaw((A, B), r, [(0, 3), (2, 3)], partitions)
        c = code((False, True))
        self.assertEqual(m.read((0, 3), False, c, True, 70)["contrast"], 0.)
        self.assertGreater(m.read((2, 3), False, c, True, 70)["contrast"], 0.)
        self.assertEqual(m.read((2, 3), False, 0, True, 70)["contrast"], 0.)
        self.assertEqual(r, before)


if __name__ == "__main__":
    main()
