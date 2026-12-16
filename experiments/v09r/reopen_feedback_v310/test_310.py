import unittest
from types import SimpleNamespace

from run_310 import Runtime,Cut,Controller,Reopen,Contrast
from rfl_question_relocation import PASS,EntryCredit,allocate,missing


class Ordinary:
    def action(self,t,x,base):
        return 2


class Entry:
    def best(self,x,a,goals,response):
        return 1,2,.5,(42,)


class Follow:
    def best(self,x,a,goals,response):
        return (3 if response[0]>=2 else 1),2,.5,(42,)


def step(t,heat,work):
    return SimpleNamespace(at=SimpleNamespace(x=(t,heat)),made=work,heat=heat+1,damaged=False,missed=False)


class ReopenTests(unittest.TestCase):
    def setUp(self):
        self.p=Controller(Ordinary(),Ordinary(),Entry(),Follow(),"feedback","option")

    def test_missing_results_are_not_failed_actual_trials(self):
        self.assertIsNone(missing(3,None))
        self.assertEqual(missing(3,(0,2,1,0)),1)
        self.assertEqual(missing(3,(0,2,1,3)),0)
        self.assertEqual(allocate((7,8,9),{7:0,8:None,9:1},2),((7,8),(9,8)))

    def test_same_entry_action_can_bind_different_controllers(self):
        for mode,next_action in ((PASS,2),(2,3)):
            r=Runtime(Cut(self.p,0,"option","entry",mode))
            action,e=r.act(0,(0,3,3),2,())
            self.assertEqual((action,e["mode"]),(2,mode))
            self.assertEqual(r.act(1,(1,4,3),2,(step(0,3,2),))[0],next_action)

    def test_alternate_entry_updates_the_real_option_origin(self):
        r=Runtime(Cut(self.p,0,"option","entry",0))
        self.assertEqual(r.act(0,(0,2,3),2,())[0],0)
        self.assertEqual(r.lookup("option").origin,(0,2,0,2))
        _,e=r.act(1,(1,3,3),2,(step(0,2,0),))
        self.assertEqual(e["state"][-1],0)
        self.assertEqual(e["response"][0],0)

    def test_learned_bypass_is_a_real_alternative_and_not_a_real_action(self):
        rows=[Contrast(j,2,1,PASS,(0,3,3,0,0,0,0,2),1,3) for j in (1,2,3)]
        credit=EntryCredit(rows,8)
        self.assertEqual(credit.validated_changes,3)
        model=Runtime(Reopen(self.p,credit,"tested"))
        b,e=model.act(0,(0,3,3),2,())
        self.assertEqual((b,e["mode"],e["reopen"][0]["choice"]),(2,PASS,PASS))
        self.assertEqual(model.act(1,(1,4,3),2,(step(0,3,2),))[0],2)

    def test_can_reopen_previously_disabled_option_with_current_real_action(self):
        class Value:
            def __init__(self,a):
                self.a=a
            def read(self,*_):
                return self.a,.1,0.,(1,)
        r=Runtime(Reopen(Reopen(self.p,Value(PASS),"inner"),Value(0),"outer"))
        self.assertEqual(r.act(0,(0,3,3),2,())[0],0)
        self.assertEqual(r.lookup("option").origin,(0,2,0,2))


if __name__=="__main__":
    unittest.main()
