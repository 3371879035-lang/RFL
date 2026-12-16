from math import log
from types import SimpleNamespace as S
import unittest

from run_313 import Plan,Drive,Choice
from rfl_revisable_policy_v313 import (Fact,Question,Pattern,Rule,questions,bound_from_success,
                                      history,edge,learn,ask,loo,mean)


def q(root,bit):
    return Question(root,1,0,1,(4,1,3), (bit,),0)


def evidence():
    z=[Fact(q(r,0),1,0) for r in range(8)]
    z.extend(Fact(q(r,1),1,3) for r in range(8,16))
    return z


class Driver:
    def __init__(self,action):
        self.action=action

    def act(self,t,x,base,prefix):
        return self.action,None


def step(t,a,heat=2,made=1):
    return S(at=S(action=a,x=(t,2,3)),made=made,heat=heat,damaged=False,missed=False)


class TestTransfer(unittest.TestCase):
    def test_bound_is_neither_a_tie_nor_a_loss(self):
        self.assertEqual(Fact(q(0,1),3,None).outcome,3)
        self.assertEqual(mean((0,0,0,1)),-.125)
        self.assertEqual(mean((1,0,0,0)),-.25)
        self.assertAlmostEqual(loo((0,0,1,1)),log(1/4)+log(2/4))

    def test_condition_derived_from_prior_feedback(self):
        data=evidence()
        a,b=(learn(data,m) for m in ("state","history"))
        self.assertEqual(a.patterns[0].axis,-1)
        self.assertEqual(b.patterns[0].axis,3)
        self.assertLess(b.score(q(3,0)),0)
        self.assertGreater(b.score(q(4,1)),0)
        missing=Question(22,1,0,1,(4,1,3),(),0)
        self.assertEqual(b.score(missing),a.score(missing))

    def test_real_answers_can_move_next_question(self):
        data=evidence()
        pool=[q(22,0),q(23,1)]
        self.assertEqual(ask(pool,data,80)[0],pool[1])

    def test_one_ordinary_success_adds_only_one_bound(self):
        s=[dict(at=dict(x=[t,2,3],action=2),made=1,heat=3,damaged=False,missed=False)
           for t in range(3)]
        row=dict(case=14,result=3,fork=0,trace=s,route=[dict(member=0,intents=[2,1])]*3)
        f=bound_from_success(row,81)
        self.assertEqual((f.before,f.after),(3,None))
        self.assertEqual(f.question.past,history(s[:f.question.tick]))
        self.assertFalse(questions(row))
        self.assertIsNone(bound_from_success(dict(row,result=2),81))
        self.assertEqual({e.tick for e in questions(dict(row,result=2))},{1,2})

    def test_first_take_old_later_switch_only_on_seen_feedback(self):
        # The previous response's made count follows five state/action and one past-action feature.
        read=Rule([Pattern(0,1,(4,0,4,0),6,1,(4,0,0,0),(0,0,4,0))])
        p=Plan(Choice(0)).extend(read)
        def drive(made):
            d=Drive([Driver(3),Driver(1)],p)
            a=d.act(0,(0,2,3),2,())
            b=d.act(1,(1,2,3),2,(step(0,a,made=made),))
            return a,b
        self.assertEqual(drive(0),(3,3))
        self.assertEqual(drive(1),(3,1))

    def test_forced_whole_trial_uses_actual_prefix_and_keeps_receiving_feedback(self):
        x=(1,2,3)
        prefix=(step(0,3),)
        q0=Question(1,1,0,1,edge(x,(3,1),0,1),history(prefix),0)
        d=Drive([Driver(3),Driver(1)],Plan(Choice(0)),q0)
        self.assertEqual(d.act(0,(0,2,3),2,()),3)
        self.assertEqual(d.act(1,x,2,prefix),1)
        self.assertEqual(d.act(2,(2,2,3),2,(*prefix,step(1,1))),1)


if __name__=="__main__":
    unittest.main()
