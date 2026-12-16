import unittest
from competition import WholePractice,capture_pilot,schedule,select
from revision import Policy

BASE=((1,),True)
A=((2,),True)
B=((3,),False)
I=Policy("test",BASE[0])
W=I.rewrite({"from":BASE,"to":A,"test":(0,-1,10,1)})
N=I.rewrite({"from":BASE,"to":B,"test":(0,-1,6,0)})
SAME=I.rewrite({"from":BASE,"to":A,"test":None})


def row(t,x):return dict(id=t,point=dict(atoms=[x]))


def runs(roles,from_,to,before=(False,True),after=(True,True)):
    return dict(task="test",roles=roles,runs=[dict(actor="left",chosen=from_,req=before),
              dict(actor="right",chosen=to,req=after)])


class Rival(unittest.TestCase):
    def test_stable_priority_and_real_plan_conflict(self):
        never=I.rewrite({"from":BASE,"to":A,"test":(0,-1,4,0)})
        # x=0 differs while x>2 agrees. Chronology puts the common edit first.
        c=[row("common edit",3),row("second common",8),row("dispute",0)]
        a,_=schedule(c,I,SAME,never,1,False)
        b,_=schedule(c,I,SAME,never,1,True)
        self.assertEqual(a[0]["task"],"common edit")
        self.assertEqual(a[0]["roles"],("current","primary"))
        self.assertEqual(b[0]["task"],"dispute")
        self.assertEqual(b[0]["roles"],("primary","rival"))
        self.assertEqual(len(schedule([row("same",9)],I,W,None,1,True)[0]),0)

    def test_mixed_outcome_does_not_support_rival(self):
        a=runs(("primary","rival"),A,B)
        b=runs(("primary","rival"),A,B,(True,False),(False,True))
        self.assertEqual(select([a]),"rival")
        self.assertEqual(select([a,b]),"primary")
        self.assertEqual(select([runs(("current","primary"),BASE,A)]),"primary")
        self.assertEqual(select([]),"primary")

    def test_pilot_pair_never_invents_current_output(self):
        e=runs(("primary","rival"),A,B)
        pairs=capture_pilot(3,[e],{"test":row("test",5)})
        p=WholePractice();p.record(3,pairs)
        self.assertEqual(p.earlier((A,B),3),[])
        self.assertEqual(p.earlier((A,B),4)[0]["y"],2)
        self.assertEqual(p.earlier((B,A),4)[0]["y"],0)
        self.assertEqual(p.earlier((BASE,B),4),[])
        self.assertIsNone(pairs[0]["kept"])
        self.assertEqual(pairs[0]["left_actor"],"left")

    def test_competing_scopes_can_differ_without_changing_target_plan(self):
        q=I.rewrite({"from":BASE,"to":A,"test":(0,-1,6,1)})
        p=I.rewrite({"from":BASE,"to":A,"test":(0,-1,14,1)})
        d,_=schedule([row("agrees",2),row("disagrees",6)],I,q,p,2,True)
        self.assertEqual([w["task"] for w in d],["disagrees","agrees"])
        self.assertEqual(d[0]["outputs"],(BASE,A))


if __name__=="__main__":unittest.main()
