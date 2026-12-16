import unittest
from random import Random

from run_290 import Arena,Policy,follow,C
from rfl_decisions import Edit,Visit
from rfl_practice import Boundary
from rfl_retention import Pair,Link
from rfl_third import Trio,Local,forecasts,action_hypothesis,prepare_third,aligned_layers,narrow_policy


def row(cid,temp,current,parent,third):
    p=Pair(cid,Visit(0,(0,temp),2,3),Visit(0,(0,temp),2,2),current,parent)
    return Trio(p,Visit(0,(0,temp),2,1),third)


class ThirdActionTests(unittest.TestCase):
    def test_not_an_alias_or_a_trade(self):
        self.assertTrue(row(0,1,1,2,3).improves_both)
        self.assertFalse(row(1,1,1,2,1).improves_both)
        self.assertFalse(row(2,1,1,0,2).improves_both)
        self.assertFalse(row(3,1,1,3,3).improves_both)

    def test_forecast_uses_measured_effects_and_not_duplicates(self):
        a=Local(1,(0,2),2,(2,-2))
        b=Local(1,(0,2),3,(3,-4))
        l=Local(4,(0,3),0,(0,2))
        v=Local(5,(0,3),1,(2,1))
        context=Visit(0,(0,2),2,3)
        base=forecasts([a,b,l,v],context,a,b,(0,1),8)
        self.assertEqual(base,forecasts([a,b,l,v,v,l],context,a,b,(0,1),8))
        self.assertEqual(action_hypothesis(base,False,Random(4)),1)
        cold=forecasts([a,b,l],context,a,b,(0,1),8)
        self.assertIsNone(cold["action_models"][1])

    def test_new_edit_is_conditioned_on_the_real_old_disagreement(self):
        parent=Policy()
        current=Policy(((Edit(0,2,3,Boundary(1,10),0,.2),),))
        p,why=prepare_third(current,parent,[row(2,2,1,2,3)])
        self.assertEqual(why["support"],[2])
        self.assertEqual(p.action(0,(0,2),2),1)
        self.assertEqual(p.action(0,(0,8),2),2)
        self.assertEqual(p.action(0,(0,2),3),3)
        self.assertEqual(p.action(1,(1,2),2),2)
        self.assertEqual(aligned_layers(p,current)[3],0)

    def test_scope_can_be_reconsidered_after_third_was_selected(self):
        prior=Policy()
        current=Policy(((Edit(0,2,3,None,0,.2),),))
        p,_=prepare_third(current,prior,[row(2,1,1,2,3)])
        left=Pair(4,Visit(0,(0,1),2,1),Visit(0,(0,1),2,3),3,2)
        right=Pair(5,Visit(0,(0,5),2,1),Visit(0,(0,5),2,3),0,1)
        scoped,h=narrow_policy(p,current,[left,right])
        self.assertEqual(h.gate.twice,6)
        self.assertEqual(scoped.action(0,(0,1),2),1)
        self.assertEqual(scoped.action(0,(0,5),2),3)

    def test_native_third_has_two_prior_complete_failures(self):
        a=Arena(29078722)
        parent=Policy()
        p=Policy(((Edit(0,2,0,None,0,.2),),))
        refs={p:Link(parent,None,0,(0,"unit"),())}
        rec,_=follow(a,a.allocate(10000,38,"B"),a.allocate(10100,8,"B"),
                     p,refs,{},"third_from_feedback",29078722,0,C)
        first={r["data"]["case"]:r["data"] for r in rec["review"] if r["kind"]=="review_answer"}
        questions=set()
        for e in rec["extra"]:
            if e["kind"]=="extra_parent_answer":
                first[e["data"]["case"]]=e["data"]
            if e["kind"]=="third_question":
                x=first[e["case"]]
                self.assertNotEqual(x["live_result"],3)
                self.assertNotEqual(x["parent_result"],3)
                self.assertNotIn(e["selected"],(x["live"]["action"],x["parent"]["action"]))
                questions.add(e["case"])
            if e["kind"]=="third_answer":
                self.assertIn(e["data"]["pair"]["case"],questions)
        self.assertTrue(questions)
        self.assertLessEqual(len(questions),3)


if __name__=="__main__":
    unittest.main()
