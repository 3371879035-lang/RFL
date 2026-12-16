from dataclasses import replace
import unittest

from run_318 import C,ACT,WAIT,Case,Reader,Effect,Book,Pair,Position,hypothesis,tested,compare_new


FR=(3,5,1,2,4,1,5,3,3,0,2,1,0,2)


def rows(a,y,roots):
    return [Effect(i,FR,a,1,y) for i in roots]


def obs(t,action):
    return dict(at=dict(x=(t,3,1,3,4,1,4,4,3),action=action),
                heat=3,made=1,damaged=False,missed=False)


def row(a,outcome):
    return dict(case=6,trace=[obs(0,0),obs(1,a)],result=outcome,route=[
        dict(answers=[(0,0,0,2,WAIT,None)],changes=[]),
        dict(answers=[(0,1,0,2,ACT,a)],changes=[(0,1,0,a)])])


class TestGeneration(unittest.TestCase):
    def test_existing_actual_useful_proposal_not_filtered(self):
        p=Reader(rows(2,3,range(5))+rows(1,0,range(5)),8)
        self.assertEqual(p.choose(FR),2)

    def test_alternative_is_read_from_a_true_outcome(self):
        p=Reader(rows(2,0,range(5))+rows(3,3,range(5)),8)
        self.assertEqual(p.choose(FR),3)
        self.assertEqual(p.value(FR,1),0.)
        self.assertIsNone(Reader(rows(2,0,range(5)),8).choose(FR))

    def test_repeated_root_not_independent_support(self):
        a=Effect(3,FR,3,1,3)
        b=Effect(4,FR,3,1,0)
        self.assertEqual(Reader([a]*10+[b],8).value(FR,3),0.)

    def test_process_hypothesis_targets_a_verified_lost_goal(self):
        p=Position(77,3,FR[:9],2,(1,3),(2,1,1),1,0)
        rows=[Pair(i,p.x,2,1,p.observed,(2,0,0)) for i in range(6)]
        rows += [Pair(i,p.x,2,3,p.observed,(3,2,2)) for i in range(6)]
        self.assertEqual(hypothesis(Book(rows),p,.5,C,9)["action"],1)

    def test_same_prefix_new_act_not_reported_as_the_old_one(self):
        a=dict(case=6,trace=[obs(0,0),obs(1,0)],result=1)
        b,c=row(2,2),row(3,3)
        q,act=tested(a,b,0)
        self.assertEqual((q.slot,act,q.frame[10]),(1,2,2))
        f,left,right=compare_new(a,b,c,0,3,q)
        self.assertEqual((f.action,f.before,f.after,left.a,right.a),(3,1,3,0,2))
        altered=dict(c,trace=[obs(0,1),obs(1,3)])
        with self.assertRaises(AssertionError):
            compare_new(a,b,altered,0,3,q)


if __name__=="__main__":
    unittest.main()
