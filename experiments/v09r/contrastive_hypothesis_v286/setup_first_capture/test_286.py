import unittest
from random import Random

from run_286 import Arena, C, Policy, block
from rfl_decisions import Contrast, Visit
from rfl_hypotheses import Notebook, category, draft, select, TRADE


def observed(case,t,x,c,y):
    return Contrast(case,Visit(t,(t,x),2,2),1,c,y)


class HypothesisTests(unittest.TestCase):
    def test_no_cross_time_cause(self):
        m = Notebook()
        m.admit(observed(0,5,1,1,3))
        m.admit(observed(1,6,8,3,2))
        self.assertIsNone(m.prepare((5,2,1)))
        self.assertIsNone(m.prepare((6,2,1)))
        self.assertEqual(category(1,2),TRADE)

    def test_nomination_is_not_use_and_real_testing_can_confirm(self):
        m = Notebook()
        k = (5,2,1)
        m.admit(observed(0,5,1,1,3))
        m.admit(observed(1,5,8,3,2))
        _,p = m.prepare(k)
        self.assertEqual((p.gate.axis,p.gate.twice),(1,9))
        base = Policy()
        self.assertEqual(draft(m,base,{k}).full,base)
        a = m.predict(k,(5,2))
        b = m.predict(k,(5,9))
        m.admit(observed(2,5,2,1,3),a)
        self.assertEqual(m.view(k).state,"pending")
        m.admit(observed(3,5,9,3,2),b)
        self.assertEqual(m.view(k).state,"supported")
        policy = draft(m,base,{k})
        self.assertEqual(policy.full.action(5,(5,2),2),1)
        self.assertEqual(policy.full.action(5,(5,9),2),2)
        self.assertEqual(policy.ungated.action(5,(5,9),2),1)

    def test_prospective_counterevidence_withdraws_support(self):
        m = Notebook()
        k = (5,2,1)
        m.admit(observed(0,5,1,1,3))
        m.admit(observed(1,5,8,3,2))
        m.prepare(k)
        for case,x,c,y in ((2,2,1,3),(3,9,3,2),(4,2,3,2),(5,9,1,3)):
            m.admit(observed(case,5,x,c,y),m.predict(k,(5,x)))
        self.assertEqual(m.theories[k][0].state,"rejected")
        self.assertIsNone(m.view(k))
        self.assertIsNone(draft(m,Policy(),{k}).ungated)

    def test_missing_side_is_selected_from_actual_sites(self):
        m = Notebook()
        k = (5,2,1)
        m.admit(observed(0,5,1,1,3))
        m.admit(observed(1,5,8,3,2))
        m.prepare(k)
        m.admit(observed(2,5,2,1,3),m.predict(k,(5,2)))
        live = [(3,Visit(5,(5,2),2,2)),(4,Visit(5,(5,9),2,2))]
        self.assertEqual(select(m,k,live,1,True,Random(3)),[live[1]])

    def test_pausing_does_not_erase_steps(self):
        arena = Arena(28675780)
        case, = arena.allocate(0,1,"B")
        original = arena.session(case,Policy())
        paid,pt = original.pause(5)
        ref = original.finish()
        alt = arena.session(case,Policy(),(5,(pt.action+1)%4)).finish()
        self.assertEqual(paid,5)
        self.assertEqual(ref.trace[:5],alt.trace[:5])
        self.assertEqual(ref.trace[5].at.x,alt.trace[5].at.x)

    def test_native_precommit(self):
        arena = Arena(28675781)
        c = dict(C,batches=2,panel=3)
        n = c["discovery_ordinary"]+c["batches"]*c["ordinary_per_batch"]
        r,_ = block(arena,arena.allocate(0,n,"A"),arena.allocate(100,3,"A"),
                    Policy(),Notebook(),"repeat_disagreement",Random(4),c)
        done, available, asked = set(),set(),set()
        for event in r["events"]:
            k = event["kind"]
            if k=="prefix_bank":
                available = {row["case"] for row in event["prefixes"] if row["visit"]}
            if k=="ask":
                if event["role"]=="rehearsal":
                    self.assertNotIn(event["case"],done)
                    self.assertIn(event["case"],available)
                    asked.add(event["case"])
                else:
                    self.assertIn(event["case"],done)
            if k=="run" and event["role"]=="ordinary":
                done.add(event["case"])
        self.assertEqual(len(done),n)
        self.assertTrue(asked)


if __name__=="__main__":
    unittest.main()
