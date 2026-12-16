from unittest import TestCase, main
from program_questions import Feedback, category, delta, recommendation


A = ((3,), True)
B = ((5,), True)


class Choice(TestCase):
    def test_proposals_borrow_only_actually_issued_fragments(self):
        f = Feedback((A, B), {3: "origin"})
        menu = dict(f.offers(A, "ordinary/x", True))
        self.assertIn(((3, 3), True), menu)
        self.assertNotIn(((3, 5), True), menu)
        f.archive_ordinary({"go": [2, 15]}, dict(chosen=[[3, 7], True],
                           slots=[[0, 3, 2]], suffix=[[5, 0, 0, 0]]), "stop-early")
        self.assertNotIn(7, f.fragments)
        self.assertNotIn((3, 7), f.completed)
        f.archive_ordinary({"go": [2, 15]}, dict(chosen=[[5], True],
                           slots=[[0, 5, 2]], suffix=[[7, 0, 0, 0]]), "executed")
        menu = dict(f.offers(A, "ordinary/x", True))
        self.assertEqual(menu[((3, 5), True)], ("compose", ("origin", "executed")))
        self.assertEqual(dict(f.offers(A, "ordinary/x", False)), {B: ("inherited", ())})

    def test_conflict_from_actual_outcomes_opens_testable_condition(self):
        f = Feedback((A, B), {})
        p0 = f.forecast([12, 1], A, B, 80)
        a, opening = f.observe("r1", 0, [12, 1], A, B, ([True, False], [True, True]), p0, "practice")
        self.assertIsNone(opening)
        p1 = f.forecast([2, 1], A, B, 80)
        b, opening = f.observe("r2", 0, [2, 1], A, B, ([True, True], [True, False]), p1, "practice")
        self.assertEqual(opening["contrast"], ("r1", "r2"))
        self.assertEqual(opening["gate"], (0, 14))
        self.assertGreater(f.forecast([12, 1], A, B, 80)["disagreement"], 0.)
        self.assertEqual(recommendation(f.draft(0), [12, 1], A), B)
        self.assertEqual(recommendation(f.draft(0), [2, 1], A), A)

    def test_trial_tradeoff_is_unresolved_in_both_directions(self):
        f = Feedback((A, B), {})
        pairs = ([True, False], [False, True])
        self.assertEqual(category(delta(*pairs)), category(delta(*pairs[::-1])))
        self.assertEqual(category(delta(*pairs)), 1)
        p = f.forecast([1, 1], B, A, 10)
        fact, new = f.observe("mixed", 0, [1, 1], B, A, pairs, p, "practice")
        self.assertEqual(fact["delta"], [-1, 1])
        self.assertFalse(f.draft(0))
        self.assertIsNone(new)
        self.assertGreater(f.forecast([1, 1], A, B, 10)["experts"][0][1], .333)


if __name__ == "__main__":
    main()
