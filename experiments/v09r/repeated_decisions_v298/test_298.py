import unittest

from run_298 import C,StudyArena,execute,capture
from rfl_applicability import Applicable,Memory
from rfl_decisions import Policy
from rfl_future_use import Site,Prepared,add_weight,with_sign,pick
from rfl_inquiry import Query,plan
from rfl_scope_learning import Context,EditKey,Fact,Scope
from rfl_sequences import Move


class ReachTests(unittest.TestCase):
    def test_pending_update_matches_actual_book_math(self):
        k=EditKey(1,2,3)
        t=Context(k,(1,9,2),(1,0))
        q=Context(k,(1,0,4),(0,0))
        o=(Fact(0,Context(k,(1,8,2),(1,0)),1,3,True),)
        b=(Fact(1,Context(k,(1,10,2),(1,0)),1,0,False),
           Fact(2,Context(k,(1,13,2),(1,0)),1,3,False))
        for n in (1,2,12):
            w=add_weight(t,q,o,b,n)
            for z,y in ((-1,0),(0,1),(1,3)):
                actual=Scope(o,(*b,Fact(9,q,1,y,False)),n).consult(t)
                self.assertEqual(with_sign(w,z),actual.mean)

    def test_earlier_unchanged_edit_means_late_baseline_is_not_reused(self):
        former=EditKey(0,2,3)
        src=Fact(7,Context(former,(0,4,2),(0,0)),1,3,True)
        later=Context(EditKey(1,2,1),(1,9,2),(1,0))
        trial=Query(20,later,0,1.)
        scope=Scope((src,),(),12)
        seen={10:(Site(0,2,(0,4,2),(0,0)),Site(1,2,(1,9,2),(1,0)))}
        m=Prepared(scope,seen).reach(trial,scope.consult(later))
        self.assertEqual((m["impact"],m["matched"],m["could_change"]),(0.,0,()))

    def test_exact_same_data_priority_changed_by_other_real_positions(self):
        a=Context(EditKey(1,2,3),(1,8,2),(0,0))
        b=Context(EditKey(2,2,0),(2,8,2),(0,0))
        qs=(Query(20,a,0,.4),Query(20,b,0,.4))
        rows={20:qs}
        keys={(20,1):(a,), (20,2):(b,)}
        book=Scope((),(),12)
        old,_,_=plan([20],book,rows,keys,"adaptive",29,0,1,4)
        other=next(x for x in qs if x!=old)
        q=other.context
        sites={100:(Site(q.key.t,q.key.was,q.x,q.lineage),)}
        actual,_,new=pick([20],book,rows,keys,sites,29,0,1,4)
        self.assertEqual(actual,other)
        self.assertEqual(new["local_context"],old.context)
        self.assertEqual(new["projected"]["could_change"],(100,))

    def test_new_positive_can_affect_repeated_choice_not_known_terminal(self):
        k=EditKey(3,0,2)
        q=Context(k,(3,3,4),(0,0))
        blank=Scope((),(),12)
        p=Prepared(blank,{101:(Site(3,0,q.x,q.lineage),)})
        # True control already succeeds: a positive effect is impossible here.
        zero=p.reach(Query(81,q,3,0.),blank.consult(q))
        self.assertEqual(zero["impact"],0.)
        nonzero=p.reach(Query(81,q,0,1.),blank.consult(q))
        self.assertEqual(nonzero["switch"],.5)
        self.assertGreater(nonzero["impact"],0.)

    def test_capture_reads_only_real_reached_observations_not_terminal(self):
        a=StudyArena(29825991)
        root,=a.allocate(10,1,"A")
        b=Applicable(Policy(),(Move(8,2,3),Move(11,2,0)),"factorized",Memory.from_trials([],12),3)
        z=[]
        actual=execute(a,z,root,b,"real")
        seen=capture(b,actual)
        self.assertEqual(seen,capture(b,dict(actual,result=actual["result"]^3)))
        self.assertEqual(len(seen),len(actual["trace"]))
        self.assertEqual(seen[0].x,actual["trace"][0]["at"]["x"])

    def test_paid_footprint_in_ceiling(self):
        a=len(C["arms"])
        z=len(C["zones"])
        ceiling=z*(C["question_each"]+C["footprint_each"]+5*C["whole_each"]*a+C["future_each"]*a
            +3*C["recheck_each"]*a+C["held_each"]*(4+2*a))+a*C["extra_max"]
        self.assertEqual(ceiling*14*C["expected_sources"]*C["repeats"],C["max_physical_steps"])


if __name__=="__main__":
    unittest.main()
