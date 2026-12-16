from dataclasses import replace
import unittest

from run_317 import C,Choice,Evidence,WAIT,add,candidates
from run_316 import Case,KEEP,Plan
from run_315 import Plan as TimedPlan
from run_314 import Plan as PulsePlan,CorePlan


def sample(i,forced,own):
    return Evidence(Case(i,0,(0,3,1,4,3,1,3,3,3,1,2),(),(1,1,None)),forced,own)


class TestMeasuredContinuation(unittest.TestCase):
    def setUp(self):
        self.base=Plan(TimedPlan(PulsePlan(CorePlan(Choice(0)))))

    def test_entry_reads_its_actually_measured_continuation(self):
        e=[sample(i,0,3) for i in range(18)]
        p,_=candidates(self.base,e,Choice(WAIT),C)
        self.assertEqual(p["proxy"].layers[-1].entry.default,KEEP)
        self.assertEqual(p["direct"].layers[-1].entry.default,WAIT)
        self.assertIsNone(e[0].first.results[2])

    def test_no_hindsight_best_arm(self):
        e=[sample(i,3,0) for i in range(18)]
        p,_=candidates(self.base,e,Choice(KEEP),C)
        self.assertEqual(p["proxy"].layers[-1].entry.default,WAIT)
        self.assertEqual(p["direct"].layers[-1].entry.default,KEEP)

    def test_primary_pair_same_future_exactly(self):
        late=Choice(KEEP,13,7,WAIT,0)
        p,_=candidates(self.base,[sample(1,2,3)],late,C)
        a,b,c=(p[k].layers[-1] for k in ("force","proxy","direct"))
        self.assertIs(b.late,c.late)
        self.assertEqual((b.method,c.method),("feedback","feedback"))
        self.assertEqual(a.entry,b.entry)
        self.assertEqual(self.base.layers,())

    def test_same_reached_act_is_not_counted_twice_or_overwritten(self):
        row=Case(33,1,sample(0,0,0).first.frame,(1,2,3),(1,2,3))
        book={row.key:row}
        add(book,replace(row,results=(1,2,None)))
        self.assertEqual(book,{row.key:row})


if __name__=="__main__":
    unittest.main()
