import unittest
from random import Random

from run_289 import Arena,Policy,practice,C,follow
from rfl_decisions import Edit,Visit
from rfl_retention import Link,Pair,narrowed,query_priority,select
from rfl_practice import Boundary


def f(i,x,c,p):
    return Pair(i,Visit(2,(2,x),2,1),Visit(2,(2,x),2,2),c,p)


class RetentionTests(unittest.TestCase):
    def test_an_ordinary_loss_is_not_a_pair(self):
        parent=Policy()
        current=Policy(((Edit(2,2,1,None,0,1.),),))
        link=Link(parent,None,2,(0,"enrol_proposed"),())
        self.assertEqual(narrowed(current,link,[]),(None,None))
        self.assertEqual(narrowed(current,link,[f(2,3,1,3)]),(None,None))

    def test_fresh_opposite_results_can_narrow_but_not_expand(self):
        parent=Policy()
        current=Policy(((Edit(2,2,1,Boundary(1,14),0,1.),),))
        link=Link(parent,None,2,(0,"enrol_proposed"),())
        p,h=narrowed(current,link,[f(1,2,3,1),f(2,6,0,1)])
        self.assertEqual((h.gate.axis,h.gate.twice),(1,8))
        self.assertEqual(p.action(2,(2,2),2),1)
        self.assertEqual(p.action(2,(2,6),2),2)
        self.assertEqual(p.action(2,(2,9),2),2)

    def test_retest_uses_actual_strata(self):
        asks=[(3,Visit(2,(2,0),2,1),0),(4,Visit(2,(2,4),2,1),1)]
        data=[f(0,0,0,3),f(1,3,1,0)]
        q=query_priority(asks,data,())
        self.assertGreater(q[3][0],q[4][0])

    def test_parent_not_automatic(self):
        q=dict(current=(3,1),parent=(2,3),narrowed=(3,3))
        self.assertEqual(select(q,{k:18 for k in q},tuple(q))["role"],"narrowed")
        self.assertEqual(select(dict(current=(3,1),parent=(2,3)),dict(current=40,parent=20),
                                ("parent","current"))["role"],"current")

    def test_real_commit_before_result_and_failed_after(self):
        arena=Arena(28977950)
        base=Policy()
        c=Policy(((Edit(0,2,0,None,0,.2),),))
        link=Link(base,None,0,(0,"unit"),())
        r=arena.allocate(10000,18,"B")
        book,pairs=practice(arena,r,c,link,"feedback_context",Random(5),C)
        complete={}
        for row in book:
            if row["kind"]=="run" and row["role"]=="ordinary_review":
                complete[row["case"]]=row["result"]
            if row["kind"]=="review_question":
                if row["role"]=="prospective":
                    self.assertNotIn(row["case"],complete)
                else:
                    self.assertEqual(row["ordinary_result"],complete[row["case"]])
                    self.assertNotEqual(row["ordinary_result"],3)
        self.assertEqual(len(complete),18)
        self.assertGreater(len(pairs),0)
        self.assertLessEqual(len(pairs),9)
        self.assertEqual(len(pairs),len({p.case for p in pairs}))

    def test_full_session_keeps_real_candidate_object(self):
        arena=Arena(28977951)
        base=Policy()
        live=Policy(((Edit(0,2,0,None,0,.2),),))
        refs={live:Link(base,None,0,(0,"unit"),())}
        log,actor=follow(arena,arena.allocate(10000,38,"A"),arena.allocate(10100,8,"A"),
                         live,refs,{},"uniform_failed_context",28977951,0,C)
        self.assertIn(log["choice"]["role"],log["choice"]["profiles"])
        self.assertEqual(len(log["choice"]["profiles"]["current"]),8)
        if log["choice"]["role"]=="parent":
            self.assertIs(actor,base)
        elif log["choice"]["role"]=="current":
            self.assertIs(actor,live)


if __name__=="__main__":
    unittest.main()
