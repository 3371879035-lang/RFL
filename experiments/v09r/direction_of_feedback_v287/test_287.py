import unittest
from math import isclose
from random import Random

from run_287 import run_block,Arena,C,Policy
from rfl_decisions import Contrast,Visit
from rfl_directional import Answer,Ledger,Trial,budget_value,choose,split_log
from rfl_hypotheses import Hypothesis,GAIN,HARM,SAME
from rfl_practice import Boundary


def truth(case,x,c,u):
    return Contrast(case,Visit(5,(5,x),2,2),1,c,u)


class DirectionTests(unittest.TestCase):
    def test_unchanged_can_never_confirm_a_direction(self):
        h=Hypothesis(Boundary(1,8),(),(.25,.25,.25,.25),
                     ((.10,.10,.70,.10),(.19,.19,.43,.19)))
        for flag,expected in ((True,"pending"),(False,"supported")):
            b=Ledger(flag)
            key=(5,2,1)
            b.theories[key].append(Trial(h,flag))
            for num,x in enumerate((1,6)):
                item=truth(100+num,x,3,3)
                response=b.admit(item,b.predict(key,item.visit.x))
                self.assertEqual(response.direction,0.)
                self.assertGreater(response.occurrence,0.)
            self.assertEqual(tuple(b.facts[key][i].ordinary for i in range(2)),(3,3))
            self.assertEqual(b.theories[key][0].state,expected)

    def test_joint_evidence_can_disagree_with_action_evidence(self):
        p=(.18,.18,.60,.04)
        q=(.15,.03,.80,.02)
        joint,z,d=split_log(p,q,GAIN)
        self.assertLess(joint,0)
        self.assertLess(z,0)
        self.assertGreater(d,0)
        self.assertTrue(isclose(z+d,joint))
        h=Hypothesis(Boundary(1,4),(),p,(q,q))
        trial=Trial(h,True)
        trial.answers.extend((Answer(1,0,GAIN,joint,z,d),Answer(2,1,SAME,0.,0.,0.)))
        self.assertEqual(trial.state,"supported")
        trial.answers.append(Answer(3,1,HARM,*split_log(p,q,HARM)))
        self.assertEqual(trial.state,"rejected")

    def test_selection_prices_opportunity_to_observe_direction(self):
        p=(.24,.12,.60,.04)
        q0=(.12,.24,.60,.04)
        q1=(.03,.06,.90,.01)
        self.assertGreater(budget_value(p,q0)[0],budget_value(p,q1)[0])
        key=(5,2,1)
        lab=Ledger(True)
        lab.theories[key].append(Trial(Hypothesis(Boundary(1,6),(),p,(q0,q1)),True))
        visits=[(1,Visit(5,(5,2),2,2)),(2,Visit(5,(5,6),2,2))]
        self.assertEqual(choose(lab,key,visits,1,"weighted",Random(0)),[visits[0]])
        self.assertFalse(lab.theories[key][0].answers)

    def test_supported_scope_read_occurs_only_after_truth(self):
        t=5
        l=Ledger(True)
        cell=(t,2,1)
        l.admit(truth(31,1,1,3))
        l.admit(truth(32,8,3,2))
        born=l.prepare(cell)
        self.assertIsNotNone(born)
        p0=l.predict(cell,(t,1))
        p1=l.predict(cell,(t,8))
        l.admit(truth(33,1,1,3),p0)
        self.assertEqual(l.view(cell).state,"pending")
        l.admit(truth(34,8,3,2),p1)
        self.assertEqual(l.view(cell).state,"supported")
        self.assertEqual(l.view(cell).idea.born,(31,32))

    def test_real_prefix_is_selected_before_terminal(self):
        n=dict(C,batches=2,panel=3)
        a=Arena(28776580)
        roots=a.allocate(0,n["discovery_ordinary"]+n["batches"]*n["ordinary_per_batch"],"A")
        r,_=run_block(a,roots,a.allocate(100,3,"A"),Policy(),Ledger(True),
                      "direction_weighted_questions",Random(19),n)
        completed=[]
        plans=0
        for e in r["events"]:
            if e["kind"]=="ask" and e["role"]=="rehearsal":
                self.assertNotIn(e["case"],completed)
                plans+=1
            if e["kind"]=="run" and e["role"]=="ordinary":
                completed.append(e["case"])
        self.assertEqual(tuple(completed),roots)
        self.assertGreater(plans,0)


if __name__=="__main__":
    unittest.main()
