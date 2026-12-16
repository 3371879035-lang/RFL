import unittest

import run_300
from rfl_consequence_scope import BaselineVisit,Head,Reference,expected,fit
from rfl_inquiry import Query
from rfl_scope_learning import Context,EditKey,Fact,Scope


class Consequence(unittest.TestCase):
    key=EditKey(2,1,2)

    def fact(self,i,y,a,x):
        return Fact(i,Context(self.key,tuple(x),(0,)),y,a,False)

    def test_different_baseline_ends_are_not_scope_conflict(self):
        r=(self.fact(1,0,3,(0,0)),self.fact(2,3,3,(0,1)))
        self.assertEqual(len(fit(r).alternatives),1)
        h=fit((*r,self.fact(3,0,0,(0,1))))
        self.assertEqual(len(h.alternatives),2)
        self.assertEqual((h.alternatives[1].cut.feature,h.alternatives[1].cut.midpoint),(1,.5))
        self.assertGreater(h.alternatives[1].at((0,0,0))[0][3],h.alternatives[1].at((0,1,0))[0][3])

    def test_silence_is_neither_damage_nor_protection_in_another_mask(self):
        r=[self.fact(1,0,1,(0,)),self.fact(2,0,0,(0,)),self.fact(3,0,0,(0,))]
        base=fit(r).alternatives[0].at((0,0))
        self.assertEqual(base[1],(.25,.25,.25,.25))
        tested=fit((*r,self.fact(4,1,1,(0,)))).alternatives[0].at((0,0))
        self.assertEqual(base[0],tested[0])
        self.assertGreater(tested[1][1],base[1][1])
        self.assertNotEqual(expected((.7,.3,0,0),base),expected((0,.3,0,.7),base))

    def test_current_executed_effect_changes_scope_and_opposite_action_forecast(self):
        low=[self.fact(i,1,3,(0,0)) for i in range(1,5)]
        high=[self.fact(i,1,0,(0,1)) for i in range(5,9)]
        v=[BaselineVisit(i,2,1,(0,float(i%2)),(0,),1) for i in range(20,32)]
        ref=Reference(v,12)
        low_c,high_c=low[0].context,high[0].context
        h=Head(Scope((),tuple(low+high),12),ref,True)
        self.assertGreater(h.value(low_c),0.)
        self.assertLess(h.value(high_c),0.)
        self.assertIsNotNone(h.question(Query(99,low_c,1,1.)))
        desc=h.question(Query(99,low_c,1,1.))
        self.assertGreater(desc["favoring"]["value"],0.)
        self.assertLessEqual(desc["opposing"]["value"],0.)
        self.assertAlmostEqual(sum(desc["expected_actual"]),1.)
        no_split=Head(Scope((),tuple(low+high),12),ref,False)
        self.assertIsNone(no_split.question(Query(99,low_c,1,1.)))

    def test_far_source_does_not_propose_cut_and_reference_can_leave_question_out(self):
        a=self.fact(1,0,3,(1,))
        b=self.fact(2,0,0,(2,))
        self.assertEqual(len(fit((a,),origin=(b,)).alternatives),1)
        t=BaselineVisit(31,2,1,(1,),(0,),3)
        ref=Reference((t,),12)
        self.assertEqual(ref.read(a.context,exclude=31),(.25,)*4)
        self.assertGreater(ref.read(a.context)[3],.25)

    def test_neutral_received_feedback_is_retained_and_can_revise_a_cut(self):
        f=[self.fact(i,0,3,(0,0)) for i in range(1,6)]
        g=[self.fact(i,0,0,(0,1)) for i in range(6,11)]
        h=[self.fact(i,0,0,(0,0)) for i in range(11,31)]
        prior=fit((*f,*g))
        new=fit((*f,*g,*h))
        self.assertLess(new.alternatives[1].at((0,0,0))[0][3],prior.alternatives[1].at((0,0,0))[0][3])
        self.assertNotEqual(new.weights,prior.weights)


if __name__=="__main__":
    unittest.main()
