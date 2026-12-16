import unittest

from run_299 import book_excluding
from rfl_future_use import Prepared,Site,pick as original
from rfl_inquiry import Query
from rfl_query_forecast import Counts,Reply,forecast,pick,probabilities,projects,responses
from rfl_scope_learning import Context,EditKey,Fact,Scope


class Forecast(unittest.TestCase):
    def setUp(self):
        self.same=EditKey(1,0,2)
        self.other=EditKey(3,1,2)
        self.ctx=Context(self.same,(4,7),())
        self.q=Query(20,self.ctx,0,1.)
        self.s=Scope((),(),12)

    def test_background_leaves_out_same_ancestry_and_edit(self):
        from dataclasses import asdict
        r=Reply(0,"seek",self.other,0)
        rows=[dict(ancestor=1,**asdict(r)),dict(ancestor=2,**asdict(r)),
              dict(ancestor=2,**asdict(Reply(0,"seek",self.same,1)))]
        h=book_excluding(rows,1)
        legal,w,hist,now=forecast(self.s.consult(self.ctx),self.q,"seek",h,Counts(),4)
        self.assertEqual((legal,hist,now),((0,1),(1,0),(0,0)))
        self.assertEqual(probabilities(legal,w["history"]),(0.,.75,.25))
        self.assertEqual(w["history"],w["online"])

    def test_new_answer_only_changes_other_key_background(self):
        h=Counts(Reply(0,"seek",self.other,0) for _ in range(9))
        n=Counts()
        b=self.s.consult(self.ctx)
        n.observe(Reply(0,"seek",self.same,1))
        legal,w,_,counts=forecast(b,self.q,"seek",h,n,4)
        self.assertEqual(counts,(0,0))
        self.assertEqual(w["online"],w["history"])
        n.observe(Reply(0,"seek",self.other,1))
        n.observe(Reply(0,"validate",self.other,1))
        legal,w,_,counts=forecast(b,self.q,"seek",h,n,4)
        self.assertEqual(counts,(0,1))
        self.assertAlmostEqual(probabilities(legal,w["online"])[2],.24)
        self.assertEqual(self.s.consult(self.ctx),b)

    def test_legal_forecast_does_not_discard_real_same_key_evidence(self):
        q=Query(3,self.ctx,3,0.)
        f=Fact(4,self.ctx,0,3,True)
        b=Scope((f,),(),12).consult(self.ctx)
        for p in forecast(b,q,"validate",Counts(),Counts(),4)[1].values():
            z=probabilities((-1,0),p)
            self.assertEqual(z[2],0.)
            self.assertAlmostEqual(sum(z),1.)
        q=self.q
        legal,w,_,_=forecast(b,q,"seek",Counts(),Counts(),4)
        self.assertAlmostEqual(probabilities(legal,w["history"])[2],.75)

    def test_projection_equals_original_for_flat_with_shared_candidates(self):
        f=Fact(4,self.ctx,0,3,True)
        s=Scope((f,),(),12)
        probes=(self.q,Query(20,Context(EditKey(1,0,3),(4,7),()),0,1.))
        rows={20:probes}
        points={(20,1):tuple(x.context for x in probes)}
        traces={21:(Site(1,0,(4,7),()),),22:(Site(1,0,(6,6),()),)}
        prep=Prepared(s,traces)
        for q in probes:
            b=s.consult(q.context)
            legal,w,*_=forecast(b,q,"seek",Counts(),Counts(),4)
            changes,matched=responses(prep,q,legal)
            self.assertEqual(projects(changes,matched,w["flat"],prep.total),prep.reach(q,b))
        prior=original([20],s,rows,points,traces,1,0,1,4)
        new=pick([20],s,rows,points,traces,1,0,4,Counts(),Counts(),"flat",4)
        self.assertEqual(prior[:2],new[:2])
        self.assertEqual(prior[2]["projected"],new[2]["projected"])

    def test_feedback_can_change_next_question_without_imagined_fact(self):
        q=Query(21,Context(self.other,(4,7),()),2,1.)
        a,b=self.q,q
        rows={20:(a,),21:(b,)}
        points={(20,1):(a.context,),(21,3):(b.context,)}
        traces={22:(Site(1,0,(4,7),()),Site(3,1,(4,7),())),}
        h=Counts(Reply(0,"seek",self.other,0) for _ in range(9))
        h.observe(Reply(2,"seek",self.same,1))
        flat=pick([20,21],self.s,rows,points,traces,1,0,4,h,Counts(),"flat",4)
        hist=pick([20,21],self.s,rows,points,traces,1,0,4,h,Counts(),"history",4)
        self.assertEqual(flat[0],a)
        self.assertEqual(hist[0],b)
        self.assertEqual(self.s.destination,())


if __name__=="__main__":
    unittest.main()
