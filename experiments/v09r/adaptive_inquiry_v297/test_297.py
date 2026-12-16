import unittest

from run_297 import C,StudyArena,execute,offered
from rfl_applicability import Applicable,Memory
from rfl_decisions import Policy
from rfl_inquiry import Query,effect_of_question,legal_feedback,plan,requested
from rfl_scope_learning import Belief,Context,EditKey,Fact,OneTest,Scope
from rfl_sequences import Move


class InquiryTests(unittest.TestCase):
    def setUp(self):
        self.old=Context(EditKey(1,2,3),(1,2,3),(0,0))
        self.new=Context(EditKey(1,2,0),(1,2,3),(0,0))
        self.origin=(Fact(1,self.old,1,3,True),)
        self.r=100
        self.views={self.r:(Query(self.r,self.old,1,1.),Query(self.r,self.new,1,1.))}
        self.options={(self.r,1):(self.old,self.new)}

    def plan(self,scope):
        return plan([self.r],scope,self.views,self.options,"adaptive",29753997,1,4,4)

    def test_negation_of_old_way_changes_purpose_of_next_question(self):
        a,family,_=self.plan(Scope(self.origin,(),12))
        self.assertEqual((a.context,family),(self.old,"validate"))
        b,change,_=self.plan(Scope(self.origin,(Fact(2,self.old,1,0,False),),12))
        self.assertEqual((b.context,change),(self.new,"seek"))

    def test_proven_new_method_can_be_queried_in_successful_new_context(self):
        self.views[self.r]=(Query(self.r,self.new,3,0.),Query(self.r,self.old,3,0.))
        first,_,_=self.plan(Scope(self.origin,(),12))
        self.assertEqual(first.context,self.old)
        observed=Fact(2,self.new,1,3,False)
        new_scope=Scope(self.origin,(observed,),12)
        self.assertEqual(set(new_scope.keys()),{self.old.key,self.new.key})
        feedback=(Fact(3,self.old,1,0,False),Fact(4,self.old,1,0,False))
        q,family,_=self.plan(Scope(self.origin,(observed,*feedback),12))
        self.assertEqual((q.context,family),(self.new,"validate"))

    def test_real_complete_reference_has_no_positive_label(self):
        self.assertEqual(legal_feedback(0),(0,1))
        self.assertEqual(legal_feedback(3),(-1,0))
        self.assertEqual(effect_of_question(Belief((1/3,)*3,(),()),0.,False,3),0)
        self.assertGreater(effect_of_question(Belief((1/3,)*3,(),()),0.,False,0),0)

    def test_equal_preplanned_quota_and_missing_type_fallback(self):
        for mode in ("alternating","blocked"):
            self.assertEqual(sum(requested(mode,2,i,16)=="validate" for i in range(16)),8)
            self.assertEqual(sum(requested(mode,3,i,16)=="seek" for i in range(16)),8)
        _,f,d=plan([self.r],Scope((),(),12),self.views,self.options,"blocked",2,0,16,4)
        self.assertEqual((d["requested"],f),("validate","seek"))

    def test_physically_asked_rerun_shares_actual_prefix(self):
        a=StudyArena(29753991)
        r,=a.allocate(22,1,"B")
        base=Policy()
        moves=(Move(7,2,3),Move(8,3,0))
        b=Applicable(base,moves,"factorized",Memory.from_trials([],12),3)
        e=[]
        old=execute(a,e,r,b,"old")
        choices,_=offered(b,old)
        q=next(x for x in choices if x.context.key.t==2)
        new=execute(a,e,r,OneTest(base,moves,b,q.context.key),"new")
        self.assertEqual(new["trace"][:2],old["trace"][:2])
        self.assertEqual(new["trace"][2]["at"]["x"],q.context.x)
        self.assertEqual(new["trace"][2]["at"]["action"],q.context.key.try_)

    def test_ceiling_charges_roles_and_whole_recheck(self):
        a=len(C["arms"])
        z=len(C["zones"])
        ceiling=z*(C["ordinary_each"]+5*C["whole_each"]*a+C["future_each"]*a
            +3*C["recheck_each"]*a+C["held_each"]*(4+2*a))+a*C["extra_max"]
        self.assertEqual(ceiling*14*C["expected_sources"]*C["repeats"],C["max_physical_steps"])


if __name__=="__main__":
    unittest.main()
