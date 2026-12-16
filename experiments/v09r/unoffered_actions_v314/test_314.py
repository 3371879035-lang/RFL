from types import SimpleNamespace as S
import unittest

from run_314 import C,CorePlan,Plan,Choice,Drive,agenda
from rfl_revisable_policy_v313 import Fact,learn
from rfl_unoffered_actions_v314 import Pair,Position,Book,category,coverage,experiment,note,positions,updated


def frame(t):
    return (t,3,1,4,3,1,3,3,3)


def raw(t,a,loss=False):
    return dict(at=dict(x=frame(t),action=a),made=1,heat=5,missed=loss,damaged=False)


class Implied:
    def act(self,t,x,base,prefix):
        return (0 if t and prefix[-1].at.action==3 else 1),None


class TestUnproposed(unittest.TestCase):
    def test_failure_can_propose_before_any_old_disagreement(self):
        row=dict(case=12,result=2,fork=None,trace=[raw(0,1),raw(1,1,True)],
                 route=[dict(member=0,intents=[1,1],pulses=())]*2)
        (missing,p),=agenda({12:row},3,5)
        self.assertTrue(missing)
        self.assertEqual((p.tick,p.allowed),(1,(0,2,3)))
        self.assertEqual(p.observed,(1,2,1))
        self.assertEqual(p.to_query(3).state,(*frame(1),1,3))

    def test_success_only_contributes_a_bound(self):
        row=dict(case=2,result=3,fork=None,trace=[raw(0,1)],
                 route=[dict(member=0,intents=[1,1],pulses=())])
        self.assertFalse(agenda({2:row},3,5))
        f=note(row,6)
        self.assertEqual((f.before,f.after),(3,None))
        self.assertIn(f.question.target,(0,2,3))

    def test_actually_measured_response_updates_trust(self):
        p=Position(33,0,frame(0),1,(0,2,3),(1,2,1),1,0)
        evidence=[Pair(i,frame(0 if i<8 else 10),1,3,(1,2,1),(3,1,0) if i<8 else (3,2,1))
                  for i in range(16)]
        b=Book(evidence)
        c=experiment(b,p,.5,C,7)
        self.assertEqual(c["action"],3)
        self.assertGreater(c["information"],0.)
        self.assertIn(coverage(b,p,7),(0,2))
        self.assertAlmostEqual(sum(c["local_p"]),1.)
        self.assertGreater(updated(c,category((1,2,1),(3,1,0))),.5)
        self.assertLess(updated(c,category((1,2,1),(3,2,1))),.5)

    def test_forced_new_action_does_not_force_suffix(self):
        p=Position(1,0,frame(0),1,(0,2,3),(1,2,1),1,0)
        d=Drive([Implied(),Implied()],Plan(CorePlan(Choice(0))),p.to_query(3))
        self.assertEqual(d.act(0,p.x,1,()),3)
        actual=S(at=S(action=3,x=p.x),made=2,heat=5,damaged=False,missed=False)
        self.assertEqual(d.act(1,frame(1),1,(actual,)),0)
        self.assertEqual(d.log[1]["pulses"],())

    def test_induced_plan_actually_changes_before_intents_diverge(self):
        p=Position(31,0,frame(0),1,(0,2,3),(1,2,1),1,0)
        r=learn([Fact(p.to_query(3),2,3)],"state")
        d=Drive([Implied(),Implied()],Plan(CorePlan(Choice(0))).extend(r))
        self.assertEqual(d.act(0,p.x,1,()),3)
        self.assertIsNone(d.core.fork)
        self.assertEqual(d.log[0]["intents"],(1,1))


if __name__=="__main__":
    unittest.main()
