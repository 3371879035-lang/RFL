import unittest
from collections import Counter
from itertools import product

from trial_memory import WholePractice, TrialView, capture_pairs, code, fit, choose
from questions import clone, choose as old_choose
from applicability import Memory
from observe import NAMES
from revision import Policy, allowed, learn_receipts

START=((2,),True)
GOAL=((4,),True)
MENU=(START,((2,),False),GOAL,((4,),False))
N=10+len(NAMES)
VALUES=((False,False),(False,True),(True,True))


def x(k):
    return [k*(i%3+1) for i in range(N)]


def pair(when,a,b,key="first"):
    return dict(id=key,cycle=when,atoms=x(10),**{"from":START,"to":GOAL},
                before=a,after=b,kept=False)


def receipt(n,cycle,out):
    return dict(id=n,cycle=cycle,atoms=x(0),policy="test fixture first",
                current=START,grid=[dict(strategy=s,cell=i,run=dict(req=out[i]))
                                     for i,s in enumerate(MENU)])


def ask(mem,r):
    return [mem.forecast(START,q,r["atoms"]) for q in MENU[1:]]


class WholeFacts(unittest.TestCase):
    def test_capture_requires_a_different_physically_selected_plan(self):
        task=lambda id,a,b:dict(task=id,results={"m/before":a,"m/candidate":b})
        data=lambda s,req,actor:dict(chosen=s,req=req,suffix=[1],actor=actor)
        p=data(START,VALUES[1],"deployed");q=data(GOAL,VALUES[1],"proposal")
        raw={"t1":{"point":{"atoms":x(3)}}}
        v=capture_pairs(3,"m",raw,[task("t1",p,q),task("same",p,{**p,"actor":"proposal"})],False)
        self.assertEqual(len(v),1);self.assertEqual(v[0]["from"],START)
        book=WholePractice();book.record(3,v)
        self.assertEqual(book.earlier((START,GOAL),3),[])
        self.assertEqual(book.earlier((START,GOAL),4)[0]["y"],1)
        self.assertEqual(book.earlier((START,GOAL),4)[0]["id"],"whole/3/t1")

    def test_reverse_recomputes_both_task_bits(self):
        book=WholePractice()
        book.record(0,[pair(0,(True,False),(False,True)),
                       pair(0,VALUES[1],VALUES[2],"positive")])
        forward=book.earlier((START,GOAL),1)
        reverse=book.earlier((GOAL,START),1)
        self.assertEqual([r["y"] for r in forward],[0,2])
        self.assertEqual([r["y"] for r in reverse],[0,0])
        self.assertEqual(book.earlier((START,((0,),False)),1),[])
        self.assertEqual([r["id"] for r in forward],[r["id"] for r in reverse])

    def test_old_rejected_whole_counterexample_changes_fitted_scope(self):
        book=WholePractice()
        book.record(0,[pair(0,VALUES[2],VALUES[1])])
        m=Memory()
        r=receipt("new",1,[VALUES[1],VALUES[1],VALUES[2],VALUES[1]])
        m.receive(r,ask(m,r))
        fresh=learn_receipts(r,"current",START,1)
        normal,_=fit(m,[],fresh,1,None)
        new,extra=fit(m,[],fresh,1,book)
        self.assertIsNone(normal["test"])
        self.assertIsNotNone(new["test"])
        self.assertIn("first",new["witness"])
        self.assertTrue(allowed(new["test"],r["atoms"]))
        self.assertFalse(allowed(new["test"],x(10)))
        self.assertEqual(len(extra),1)
        self.assertEqual(len(m.events),1)

    def test_all_speculative_answers_agree_with_real_fit_and_never_write(self):
        m=Memory();book=WholePractice()
        book.record(0,[pair(0,VALUES[2],VALUES[1])])
        r=receipt("new",1,[VALUES[1]]*4)
        forecast=ask(m,r)
        branches=TrialView(m,[],1,book).project(dict(expect=forecast),dict(point=dict(atoms=r["atoms"])),VALUES[1])
        for labels,_,p in branches:
            other=clone(m)
            r1=receipt("new",1,[VALUES[1]]+[VALUES[i] for i in labels])
            other.receive(r1,forecast)
            fresh=learn_receipts(r1,"current",START,1)
            actual,_=fit(other,[],fresh,1,book)
            self.assertEqual(p,code(actual))
        self.assertEqual(m.events,{})
        self.assertEqual(book.ids,{"first"})

    def test_control_is_same_v269_selection(self):
        public=[("a",x(0)),("b",x(2))]
        ready=[(dict(id=k,point=dict(atoms=v,public=dict(go=[0,8]))),dict(chosen=START,req=VALUES[0]))
               for k,v in public]
        actor=Policy("test",START[0])
        a=choose(ready,actor,START,[],Memory(),0,public,None)
        b=old_choose(ready,actor,START,[],Memory(),0,public,"decision")
        self.assertTrue(all(a[k]==b[k] for k in ("chosen","available","scores","preanswer")))


if __name__=="__main__":
    unittest.main()
