from types import SimpleNamespace as S
import unittest

from run_316 import C,Drive,Plan,Layer,Choice
from run_315 import Plan as TimedPlan
from run_314 import Plan as PulsePlan,CorePlan
from rfl_revisable_policy_v313 import Rule,Pattern
from rfl_feedback_reconsideration_v316 import KEEP,ACT,WAIT,Case,process,fit


def x(t):
    return(t,3,1,4,3,1,3,3,3)


def step(t,made=1):
    return S(at=S(action=1,x=x(t)),made=made,heat=3,damaged=False,missed=False)


class Constant:
    def act(self,*args):
        return 1,None


def driver(p):
    plan=Plan(TimedPlan(PulsePlan(CorePlan(Choice(0))))).add(p)
    rules=(Rule([Pattern(1,2,(0,0,5,0))]),)
    return Drive([Constant(),Constant()],plan,rules)


class TestFeedback(unittest.TestCase):
    def test_observing_again_is_a_new_decision(self):
        d=driver(Layer("feedback",Choice(WAIT),Choice(KEEP,14,2,WAIT,ACT)))
        self.assertEqual(d.act(0,x(0),1,()),1)
        self.assertEqual(d.act(1,x(1),1,(step(0),)),1)
        self.assertEqual(d.act(2,x(2),1,(step(0),step(1))),2)
        self.assertEqual([r["rechecks"][0][-1] for r in d.log],[WAIT,WAIT,ACT])

    def test_ending_this_edit_really_stays_with_ordinary_actions(self):
        d=driver(Layer("state",Choice(WAIT),Choice(KEEP)))
        self.assertEqual(d.act(0,x(0),1,()),1)
        self.assertEqual(d.act(1,x(1),1,(step(0),)),1)
        self.assertEqual(d.act(2,x(2),1,(step(0),step(1))),1)
        self.assertEqual(d.log[1]["rechecks"][0][-1],KEEP)
        self.assertFalse(d.log[2]["rechecks"])

    def test_script_has_no_repeated_alterations(self):
        d=driver(Layer("test",Choice(KEEP),Choice(KEEP),2))
        tape=[]
        actions=[]
        for t in range(5):
            actions.append(d.act(t,x(t),1,tuple(tape)))
            tape.append(step(t))
        self.assertEqual(actions,[1,1,2,1,1])

    def test_conditions_can_read_real_intervening_feedback(self):
        good,bad=(1,2,2),(1,0,3)
        zs=[Case(i,1,(*x(2),1,2),(k,),bad if k else good)
            for i in range(30) for k in (i%2,)]
        a,_=fit(zs,"state",C)
        b,info=fit(zs,"feedback",C)
        self.assertIsNone(a.axis)
        self.assertEqual(b.axis,11)
        self.assertEqual(b.read(zs[1].view("feedback")),WAIT)
        self.assertGreater(info["cv_chosen"],info["cv_base"])

    def test_one_root_total_mass_even_at_different_decisions(self):
        a=Case(7,1,(*x(1),1,2),process((0,1,2),(step(0),)),(1,3,None))
        b=Case(8,1,(*x(1),1,2),a.process,(3,2,1))
        p,info=fit([a,b],"state",C)
        q,j=fit([a,b,Case(a.root,2,a.frame,a.process,a.results)],"state",C)
        self.assertEqual((q,j["roots"],j["records"]),(p,2,3))
        self.assertAlmostEqual(j["cv_base"],info["cv_base"])
        self.assertIsNone(a.results[2])
        self.assertFalse(Case(1,1,a.frame,a.process,(3,3,None)).possible())


if __name__=="__main__":
    unittest.main()
