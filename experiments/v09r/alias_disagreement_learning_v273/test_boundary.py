import unittest
from math import isclose
from boundary import Learner,Policy,cut,origins,allowed
from observe import NAMES

P=((1,),True);Q=((4,),False);ROOT=Policy("fake",P[0]);N=10+len(NAMES)
A=(0,-1,8,1);B=(1,-1,8,1)

def x(a,b):
    return [a,b]+[0]*(N-2)

def row(a,b):
    return dict(point=dict(atoms=x(a,b)))

def origin():
    rows=[dict(id="positive",cycle=-1,atoms=x(2,2),delta=[1,0],y=2),
          dict(id="negative",cycle=-1,atoms=x(8,8),delta=[-1,0],y=0)]
    r=dict(kind="relative",default=None,other={"from":P,"to":Q,"test":None},cycle=0,
           cases=[dict(pair=(P,Q),test=A)])
    return dict(before=ROOT.state(),macro=P[0],structure=r,pair=(P,Q),columns=[A,B],rows=rows)


class Scope(unittest.TestCase):
    def test_normalize_integer_threshold_preserves_both_sides(self):
        for k in (-5,-2,1,8):
            for i in (0,1):
                cfg=(0,-1,k,i)
                self.assertEqual([allowed(cfg,x(v,1)) for v in range(-6,10)],
                                 [allowed(cut(cfg),x(v,1)) for v in range(-6,10)])

    def test_need_actual_behavior_disagreement_to_purchase_information(self):
        a=Learner(origin());options=[row(2,2),row(2,8)]
        self.assertTrue(all(isclose(v[-1],.5) for v in a.table()))
        c,prob=a.ask(options,True)
        self.assertEqual(c,1);self.assertAlmostEqual(prob[0]["mi"],0);self.assertGreater(prob[1]["mi"],0)
        self.assertEqual(a.ask(options,False)[0],0)

    def test_true_answer_selects_different_rule(self):
        a=Learner(origin());target=row(2,8)
        self.assertEqual(a.draft(0)[0],A)
        a.note("actual",0,target,[True,True],[False,True])
        self.assertEqual(a.draft(0)[0],B)
        self.assertEqual(a.policy(B).at(target["point"]["atoms"]),P)

    def test_common_refutation_can_generate_new_condition_and_not_fake_facts(self):
        a=Learner(origin())
        a.note("harmed low both",0,row(2,2),[True,True],[False,False])
        a.note("improved high both",0,row(7,7),[False,False],[True,True])
        h,kind=a.draft(0)
        self.assertEqual(kind,"new from paired evidence")
        self.assertNotIn(h,(A,B))
        self.assertEqual(len(a.rows),4)

    def test_actual_cohort_keeps_only_same_evidence_on_all_seven(self):
        rows=list(origins())
        self.assertEqual(len(rows),7)
        for r in rows:
            q=Learner(r);self.assertGreater(len(q.cuts),1)
            self.assertTrue(all(isclose(w[3],1/len(q.cuts)) for w in q.table()))


if __name__=="__main__":unittest.main()
