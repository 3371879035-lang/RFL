import unittest
from types import SimpleNamespace as S

from run_315 import C,Plan,PulsePlan,Choice,Drive,proposal
from rfl_revisable_policy_v313 import Rule,Pattern
from rfl_prospective_timing_v315 import BASE,NOW,WAIT,Risk,Case,Point,experience,learn
from run_314 import CorePlan


def frame(t):
    return (t,3,1,4,3,1,3,3,3)


class Constant:
    def act(self,*args):
        return 1,None


def controller(mode,proposals):
    return Drive((Constant(),Constant()),Plan(PulsePlan(CorePlan(Choice(0)))).add("test",Choice(mode)),proposals)


class TestTiming(unittest.TestCase):
    def test_risk_excludes_the_whole_root(self):
        x=frame(0)
        p=Risk((Point(3,x,1,True),Point(3,x,1,True),Point(4,x,1,False)),12)
        self.assertEqual(p.read(x,1),500)
        self.assertEqual(p.read(x,1,exclude=3),333)
        self.assertEqual(p.read(x,2),500)

    def test_only_a_lost_live_goal_teaches_risk(self):
        row=dict(case=3,trace=[dict(at=dict(x=(*frame(0)[:-1],1),action=1),missed=False,damaged=True),
                              dict(at=dict(x=frame(1),action=1),missed=False,damaged=True)])
        self.assertEqual([r.lost for r in experience(row)],[False,True])

    def test_candidate_failure_can_start_trial_without_blame_on_success(self):
        x=frame(2)
        a=Case(1,x,1,2,(3,2,None))
        self.assertTrue(a.possible())
        self.assertIsNone(a.evidence("state",None).outcomes[2])
        self.assertFalse(Case(2,x,1,2,(3,3,None)).possible())
        self.assertFalse(Case(3,x,1,2,(3,2,3)).possible())

    def test_wait_reconsiders_after_real_observation(self):
        have=(0,0,3,0)
        lack=(3,0,0,0)
        rule=Rule([Pattern(1,2,have,0,0,have,lack),Pattern(1,3,have,0,0,lack,have)])
        x=frame(0)
        self.assertEqual(proposal((rule,),x,(1,1),1),2)
        n=controller(NOW,(rule,))
        w=controller(WAIT,(rule,))
        b=controller(BASE,(rule,))
        self.assertEqual([d.act(0,x,1,()) for d in (n,w,b)],[2,1,1])
        self.assertEqual(w.log[0]["decisions"],[(0,1,2,WAIT,None)])
        step=S(at=S(action=1,x=x),made=1,heat=3,damaged=False,missed=False)
        self.assertEqual(w.act(1,frame(1),1,(step,)),3)
        self.assertEqual(w.log[1]["timed"],[(0,1,3)])
        self.assertEqual(b.act(1,frame(1),1,(step,)),1)

    def test_better_wait_comparisons_can_reverse_the_default(self):
        rows=[Case(i,frame(i%2),1,2,(2,0,3)) for i in range(20)]
        p,info=learn(rows,Risk([],12),C)
        self.assertEqual(p["global"].default,WAIT)
        self.assertEqual(info["state"]["complete"],20)
        sparse=[Case(i,frame(i%2),1,2,(2,3,None)) for i in range(20)]
        p,info=learn(sparse,Risk([],12),C)
        self.assertEqual(p["global"].default,NOW)
        self.assertEqual(info["state"]["partial"],20)


if __name__=="__main__":
    unittest.main()
