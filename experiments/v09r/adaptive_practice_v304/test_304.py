import unittest

from run_304 import open_questions
from rfl_adaptive_practice import Estimate,First,Question,Second,SparsePractice
from rfl_live_response import Opening,Response


class Questions(unittest.TestCase):
    def setUp(self):
        self.h=Opening(0,0,2,(0,4,1))
        self.base=Response(Opening(0,0,0,self.h.x),(1,4,1),0,(1,0,0,0))
        self.a=Response(Opening(0,0,2,self.h.x),(1,5,1),0,(1,1,0,0))

    def test_no_suffix_candidate_until_actual_opening_survives(self):
        real=First(123,self.base.first,1,1,self.base)
        data=SparsePractice((real,),(),12)
        before=list(open_questions(123,self.h,data))
        self.assertIn(Question(123,self.h,2,None),before)
        self.assertNotIn(Question(123,self.h,2,1),before)
        ended=First(123,self.a.first,1,3,None)
        choices=list(open_questions(123,self.h,SparsePractice((real,ended),(),12)))
        self.assertFalse(any(q.first==2 for q in choices))
        live=First(123,self.a.first,1,1,self.a)
        choices=list(open_questions(123,self.h,SparsePractice((real,live),(),12)))
        self.assertIn(Question(123,self.h,2,1),choices)
        self.assertNotIn(Question(123,self.h,2,0),choices)

    def test_untested_selected_suffix_is_unknown_not_follow_result(self):
        a,b=First(1,self.a.first,1,1,self.a),First(2,self.a.first,1,1,self.a)
        win=Second(1,self.a,3,1,3)
        book=SparsePractice((a,b),(win,),12)
        self.assertEqual(book.project(a),(None,1))
        self.assertEqual(book.project(b),(3,None))
        _,c=book.opening_values(self.h)
        self.assertEqual(c[2].mass,1.)
        self.assertEqual(c[2].unknown,1.)
        self.assertEqual(c[2].bounds,(-1/3,1/3))

    def test_actual_loss_is_observed_even_with_zero_mask(self):
        a,b=First(1,self.a.first,1,1,self.a),First(2,self.a.first,1,1,self.a)
        evidence=(Second(1,self.a,3,1,3),Second(2,self.a,3,1,0))
        book=SparsePractice((a,b),evidence,12)
        self.assertEqual(book.project(b),(3,0))
        _,c=book.opening_values(self.h)
        self.assertEqual(c[2].mass,2)
        self.assertEqual(c[2].votes[0],1)

    def test_same_root_tail_evidence_not_its_own_teacher(self):
        a=First(1,self.a.first,1,1,self.a)
        b=Second(1,self.a,3,1,3)
        book=SparsePractice((a,),(b,),12)
        self.assertEqual(book.tail("live",self.a.first,self.a).action,3)
        self.assertEqual(book.project(a),(None,1))

    def test_prospective_question_only_scores_possible_answers(self):
        actual=First(444,self.base.first,1,1,self.base)
        book=SparsePractice((actual,),(),12)
        q=Question(444,self.h,2,None)
        p=book.ask(q)
        self.assertEqual(p["prior"],(.25,)*4)
        self.assertTrue(p["could_change"][3])
        self.assertEqual(len(book.first),1)
        self.assertEqual(book.second,())
        self.assertEqual(Estimate().after(1),.5)


if __name__=="__main__":
    unittest.main()
