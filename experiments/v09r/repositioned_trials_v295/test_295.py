import unittest
from dataclasses import replace

from run_295 import C,StudyArena,execute
from rfl_applicability import Applicable,Memory
from rfl_decisions import Policy,Visit
from rfl_reposition import Experience,Intervention,Location,Mended,announce,locations
from rfl_sequences import Move,Program


def tape(actions, fail, survived=2):
    trace=[]
    for i,a in enumerate(actions):
        x=(i,2,1,3,4,1,4,15,3 if i<=fail else survived)
        trace.append(dict(at=dict(t=i,x=x,base=2,action=a),missed=i==fail,damaged=False))
    return dict(result=survived,trace=trace)


class RepositionTests(unittest.TestCase):
    def test_open_where_actual_goal_is_still_live(self):
        a=tape([0,1,1,2],1)
        c=tape([0,2,1,2],1)
        q=locations(a,c,a,a)
        self.assertEqual([s.tick for s in q],[0,1])
        self.assertEqual(q[1].menu,(0,3))
        self.assertEqual(q[0].menu,(1,2,3))
        self.assertEqual([s.incumbent for s in q],[0,1])
        self.assertEqual(q[1].loss_tick,1)

    def test_other_prefix_keeps_untested_cause_open(self):
        a=tape([0,1,1],2)
        c=tape([1,0,1],2)
        q=locations(a,c,a,a)
        self.assertNotIn(1,q[0].menu)
        self.assertIn(0,q[1].menu)
        self.assertEqual(locations(a,dict(c,result=3),a,a),())

    def test_uniform_position_and_guided_action_are_separate(self):
        a=tape([0,1,1,2],1)
        c=tape([0,2,1,2],1)
        q=locations(a,c,a,a)
        new,_action,e=announce(q,(),"uniform_place",87,12)
        self.assertEqual(new,q[e["unconditioned"]])
        f=tuple(replace(x,attention=x.attention if x.tick==1 else 1e-12) for x in q)
        r,_a,read=announce(f,(),"feedback_place",87,12)
        self.assertEqual(r.tick,1)
        self.assertEqual(read["index"],read["without_experience"])

    def test_live_change_is_at_reached_old_incoming_action(self):
        a=StudyArena(29583991)
        root,=a.allocate(1,1,"B")
        base=Policy()
        first=Program(base,())
        logs=[]
        r=execute(a,logs,root,first,"old")
        s=r["trace"][1]["at"]
        v=Location(1,1,2,s["x"],s["action"],((s["action"]+1)%4,),(),1.)
        n=Intervention(base,(),first,v,v.menu[0])
        q=execute(a,logs,root,n,"new")
        self.assertEqual(q["trace"][:1],r["trace"][:1])
        self.assertEqual(q["trace"][1]["at"]["x"],s["x"])
        self.assertEqual(q["trace"][1]["at"]["action"],v.menu[0])

    def test_mended_stops_after_one_extra_and_uses_real_prefix(self):
        base=Policy()
        old=Applicable(base,(Move(3,2,1),Move(4,1,0)),"factorized",Memory.from_trials([],12),3)
        refs=(0,0,0,0)
        facts=(Experience(1,0,1,(3,),2,3,refs,1),Experience(2,1,1,(3,),2,3,refs,1))
        n=Mended(base,old.moves,old,facts)
        self.assertEqual(n.action(0,(3,),2,()),3)
        class Step:
            at=Visit(0,(3,),2,3)
        self.assertEqual(n.action(1,(3,),2,(Step(),)),2)

    def test_cost_bound(self):
        a=len(C["arms"])
        z=len(C["zones"])
        life=(2*z*C["ordinary_each"]+3*z*C["main_queries_each"]+(1+a)*C["extra_max"]
             +7*C["whole_each"]*z*a+C["future_each"]*z*a+3*C["recheck_each"]*z*a
             +C["held_each"]*z*(1+a))
        self.assertEqual(life*C["expected_histories"]*C["repeats"]*14,C["max_physical_steps"])


if __name__=="__main__":
    unittest.main()
