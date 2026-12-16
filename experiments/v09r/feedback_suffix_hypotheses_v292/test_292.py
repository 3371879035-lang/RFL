import unittest

from run_292 import StudyArena, Policy
from rfl_decisions import Visit
from rfl_sequences import Move, Program, beats, composition, interaction, loci, losses, single_actions


class Flat:
    def predict(self, _case, _x, actions, _n):
        return {a: dict(local=(.25,)*4, whole=(.25,)*4) for a in actions}


def observed(actions, lost, at):
    out = []
    for k, a in enumerate(actions):
        x = (k, 0, 0, 3, 2, 1, 2, 15, 3 if k <= at else 3 & ~lost)
        out.append(dict(at=dict(t=k, x=x, action=a, base=2),
                        missed=(k==at and lost==1), damaged=(k==at and lost==2)))
    return dict(trace=out, result=3 & ~lost)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.c = observed((2, 2, 2, 2, 2), 1, 3)
        self.p = observed((1, 2, 2, 2, 1), 1, 3)
        self.h = observed((3, 2, 2, 2, 2), 1, 3)

    def test_let_event_order_define_available_questions(self):
        q = loci(self.c, self.p, self.h, 0)
        self.assertEqual([(x["tick"], x["goal"]) for x in q], [(1,1), (2,1), (3,1)])
        self.assertEqual(q[-1]["recurrent"], [(0,3,0.), (1,3,0.)])
        self.assertEqual(q[-1]["attention"], 3.)
        self.assertEqual(loci(self.c, self.p, observed((3,2,2,2,2), 1, 0), 0), [])
        self.assertEqual(loci(observed((2,)*5, 2, 3), observed((1,)*5, 2, 3), self.h, 0), [])

    def test_fixed_scope_but_new_location_and_true_single_counterpart(self):
        q = loci(self.c, self.p, self.h, 0)
        h = Move(0, 2, 3)
        args = (Flat(), 9, self.c, self.p, self.h, h, q)
        fb, note = composition(*args, "feedback_locus", 8, .1, .1)
        uni, ctl = composition(*args, "uniform_locus", 8, .1, .1)
        self.assertEqual(note["target"]["tick"], 3)
        self.assertEqual(ctl["target"]["tick"], 1)
        self.assertEqual(fb[0], (Move(3,2,0),))
        self.assertEqual(fb[1], (h,Move(3,2,0)))
        self.assertNotEqual(fb, uni)
        (p,s), why = single_actions(Flat(), 9, self.c, self.p, h, 8, .3, .3)
        self.assertNotEqual(p,s)
        self.assertEqual(why["options"], 13)

    def test_tail_depends_on_observed_head(self):
        fixed = Policy()
        p = Program(fixed, (Move(0,2,3), Move(2,2,1)))
        good = Visit(0, (0,), 2, 3)
        ignored = Visit(0, (0,), 0, 3)
        X = type("X", (), {})
        def prefix(v):
            a = X()
            a.at = v
            return (a,a)
        self.assertEqual(p.action(0, (0,), 2, ()), 3)
        self.assertEqual(p.action(2, (2,), 2, prefix(good)), 1)
        self.assertEqual(p.action(2, (2,), 2, prefix(ignored)), 2)

    def test_same_program_operates_in_a_live_session(self):
        a = StudyArena(29260599)
        root, = a.allocate(0, 1, "B")
        p = Policy()
        ordinary = a.session(root, p).finish()
        first = ordinary.trace[0].at
        move = Move(0, first.action, (first.action+1)%4)
        h = a.session(root, Program(p, (move,))).finish()
        follow = h.trace[1].at
        pair = Program(p, (move, Move(1, follow.action, (follow.action+1)%4)))
        j = a.session(root, pair).finish()
        self.assertEqual(j.trace[:1], h.trace[:1])
        self.assertEqual(j.trace[1].at.x, follow.x)
        self.assertNotEqual(j.trace[1].at.action, follow.action)

    def test_whole_bits_not_scalar_scores(self):
        self.assertEqual(interaction(0,2,2,3), {1:1, 2:-1})
        self.assertTrue(beats(3, (0,1,2)))
        self.assertFalse(beats(2, (0,1,0)))
        self.assertFalse(beats(3, (1,3,2)))
        self.assertEqual(losses(observed((2,)*4, 1, 7)), {1:3})


if __name__ == "__main__":
    unittest.main()
