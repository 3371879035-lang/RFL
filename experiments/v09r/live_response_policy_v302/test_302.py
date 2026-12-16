import unittest
from types import SimpleNamespace as S

import run_302
from rfl_live_response import Opening,Reply,Responder,Response,Responses,TestContinuation,measured_output


class Backbone:
    def action(self,t,x,base,prefix):
        return base


class First:
    backbone=Backbone()

    def action(self,t,x,base,prefix):
        return 3 if t==0 else base


class ResponseTest(unittest.TestCase):
    def setUp(self):
        self.start=Opening(0,0,3,(0,3,4))
        self.next=(1,4,2)
        self.a=Response(self.start,self.next,0,(1,1,0,0))
        self.b=Response(self.start,self.next,0,(3,1,0,0))
        self.book=Responses((Reply(1,self.a,1,(1,3,0,1)),Reply(2,self.b,1,(1,0,3,1))),1)

    def step(self,made):
        return S(at=S(t=0,x=self.start.x,base=0,action=3),made=made,heat=4,damaged=False,missed=False)

    def test_same_state_and_different_actual_reaction_can_change_choice(self):
        r=self.book
        self.assertEqual(r.read("plan",self.start).action,1)
        self.assertEqual(r.read("state",self.start,self.a),r.read("state",self.start,self.b))
        self.assertEqual(r.read("live",self.start,self.a).action,1)
        self.assertEqual(r.read("live",self.start,self.b).action,2)

    def test_fixed_intention_commits_before_first_reaction(self):
        r=Responder(None,(),First(),"plan",self.book)
        a,e=r.decide(0,self.start.x,0,(),None)
        self.assertEqual(a,3)
        self.assertIsNotNone(e["planned"])
        for signal in (1,3):
            action,seen=r.decide(1,self.next,0,(self.step(signal),),e["planned"])
            self.assertEqual(action,1)
            self.assertEqual(seen["intent"],e["planned"])

    def test_live_actual_telemetry_at_next_step_and_back_to_ordinary_after(self):
        r=Responder(None,(),First(),"live",self.book)
        a,e=r.decide(0,self.start.x,0,(),None)
        self.assertEqual(a,3)
        self.assertIsNone(e["planned"])
        step=self.step(3)  # Only public fields; no unseen trajectory or final answer.
        self.assertEqual(measured_output(step),(3,1,0,0))
        action,seen=r.decide(1,self.next,0,(step,),None)
        self.assertEqual(action,2)
        self.assertEqual(seen["seen"]["measured"],(3,1,0,0))
        self.assertEqual(r.decide(2,(2,3,3),1,(step,),None),(1,None))

    def test_data_only_updates_whats_supported_and_keeps_noop_available(self):
        r=Responses((),12)
        self.assertIsNone(r.read("live",self.start,self.a).action)
        r=Responses((Reply(17,self.a,3,(3,1,2,0)),),12)
        self.assertIsNone(r.read("live",self.start,self.a).action)
        self.assertTrue(all(v<0 for v in r.read("live",self.start,self.a).values[1:]))

    def test_test_actor_changes_second_only(self):
        p=TestContinuation(None,(),First(),1,2)
        self.assertEqual([p.action(i,(i,2,3),1,()) for i in range(3)],[3,2,1])


if __name__=="__main__":
    unittest.main()
