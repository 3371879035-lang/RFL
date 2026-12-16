from copy import deepcopy
from random import Random
from unittest import TestCase, main

from boundary_value import Boundary, outcome, partitions, signed
from study import PRIOR, SCOPE, nominate


A, B = ((), True), ((5,), True)


def fact(key="first", x=(0, 0), req=((False, True), (True, True)), pair=(A, B)):
    return dict(id=key, x=x, req=req, programs=pair)


class LearnWhere(TestCase):
    def test_another_context_is_not_already_failure(self):
        past = [fact()]
        before = deepcopy(past)
        scope = Boundary((A, B), past, [(0, 0), (1, 0)])
        same, other = scope.value((0, 0), False), scope.value((1, 0), False)
        self.assertAlmostEqual(same["bonus"], 0.)
        self.assertGreater(other["bonus"], .04)
        self.assertEqual(other["supportive"], ["first"])
        self.assertEqual(other["opposed"], [])
        self.assertAlmostEqual(sum(other["forecast"]), 1.)
        self.assertEqual(past, before)

    def test_unseen_and_duplicate_fields_do_not_supply_extra_evidence(self):
        self.assertEqual(Boundary((A, B), [], [(0, 0), (1, 0)]).value((1, 0), False)["bonus"], 0.)
        self.assertEqual(partitions([(0, 2), (1, 1), (1, 1)]), partitions([(0,), (1,), (1,)]))
        a = Boundary((A, B), [fact()], [(1, 1)]).value((1, 1), False)
        b = Boundary((A, B), [fact(x=(0,))], [(1,)]).value((1,), False)
        self.assertEqual(a, b)

    def test_reverse_keeps_real_tradeoff_and_swaps_support(self):
        hist = [fact(), fact("mixed", x=(0, 0), pair=(B, A),
                             req=((False, True), (True, False)))]
        domain = Boundary((A, B), hist, [(0, 0), (1, 0)])
        a = domain.value((1, 0), False)
        b = domain.value((1, 0), True)
        self.assertAlmostEqual(a["bonus"], b["bonus"])
        self.assertEqual(a["supportive"], b["opposed"])
        self.assertEqual(a["forecast"][2], b["forecast"][0])
        self.assertGreater(a["forecast"][3], a["forecast"][1])
        self.assertEqual(outcome(signed(*hist[1]["req"])), 3)

    def test_same_legal_menu_changes_which_experiment_to_buy(self):
        class Head:
            index = {(A, B): [fact()]}
            def offers(self, a, rid, opened):
                return [(B, ("inherited", ()))]
            def forecast(self, x, a, b, steps):
                return {"ranking": 1e-6 if x == (0, 0) else 0.}

        subjects = [(dict(id=str(i), at=48, point=dict(atoms=(i, 0))), None) for i in (0, 1)]
        current = {str(i): dict(req=[False, True], chosen=A) for i in (0, 1)}
        a = nominate(Head(), PRIOR, subjects, current, set(), Random(0))
        b = nominate(Head(), SCOPE, subjects, current, set(), Random(0))
        self.assertEqual(a[0][0]["id"], "0")
        self.assertEqual(b[0][0]["id"], "1")
        self.assertTrue(b[-1]["changed"])


if __name__ == "__main__":
    main()
