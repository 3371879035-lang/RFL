import unittest
from collections import Counter
from random import Random

from study import C, Dispatch, cycle, diff
from rfl_decisions import Book, Contrast, Policy, Visit, estimate


def fact(i, t, heat, c, r):
    return Contrast(i,Visit(t,(t,heat),2,2),0,c,r)


class DecisionTest(unittest.TestCase):
    def test_no_effect_is_not_new_reference(self):
        self.assertEqual(estimate([])[0],0.)
        self.assertGreater(estimate([])[1],0.)
        self.assertEqual(estimate([fact(1,3,4,1,2)])[0],0.)  # a trade-off
        self.assertLess(estimate([fact(i,3,4,3,1) for i in range(3)])[0],0.)

    def test_actual_conflict_induces_usable_condition(self):
        b = Book()
        for j in range(8):
            key, *_ = b.admit(fact(j,5,2,1,3))
        for j in range(8,16):
            key, _, g = b.admit(fact(j,5,8,3,1))
        self.assertEqual((g.axis,g.twice),(1,10))
        new = b.propose(Policy(),{key})
        self.assertEqual(new.action(5,(5,2),2),0)
        self.assertEqual(new.action(5,(5,8),2),2)
        self.assertEqual(new.action(0,(0,2),2),2)
        self.assertEqual(b.propose(Policy(),{key},True),Policy())

    def test_new_feedback_can_withdraw_old_edit(self):
        mem = Book(split=False)
        k,*_ = mem.admit(fact(0,7,4,1,3))
        old = mem.propose(Policy(),{k})
        self.assertEqual(old.action(7,(7,4),2),0)
        for j in range(10):
            mem.admit(fact(j+1,7,4,3,1))
        self.assertEqual(mem.propose(old,{k}),Policy())

    def test_real_restart_reaches_same_public_prefix(self):
        p = Dispatch(28575333)
        id, = p.allocate(0,1,"B")
        normal = p.execute(id,Policy())
        v = normal.trace[6].at
        other = (v.action+1)%4
        probe = p.execute(id,Policy(),override=(v.t,other))
        self.assertEqual(normal.trace[:v.t],probe.trace[:v.t])
        self.assertEqual(probe.trace[v.t].at.x,v.x)
        self.assertEqual(diff(probe,Policy()),6)

    def test_precommit_before_terminal_and_normal_budget(self):
        p = Dispatch(28575334)
        ids,panel = p.allocate(0,8,"A"),p.allocate(100,8,"A")
        b = Book()
        r,_ = cycle(p,ids,panel,b,Policy(),"opening_directed",Random(16),C)
        seen = set()
        count = Counter()
        for e in r["events"]:
            if e["kind"] == "question":
                self.assertLess(e["point"]["t"],2)
                self.assertEqual(e["case"] in seen,e["role"] == "diagnostic")
                count[e["role"]] += 1
            if e["kind"] == "run" and e["role"] == "ordinary":
                seen.add(e["case"])
        self.assertEqual(count["rehearsal"],2)
        self.assertEqual(len(seen),8)
        self.assertEqual(sum(len(a) for a in b.facts.values()),sum(count.values()))


if __name__ == "__main__":
    unittest.main()
