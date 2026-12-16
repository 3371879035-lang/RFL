import unittest
from itertools import product

from questions import (Memory, View, answers, clone, code, disagreement,
                       legal_labels, plan, reaction)
from applicability import suggest
from revision import learn_receipts
from observe import NAMES

S=((0,),True)
MENU=(S,((0,),False),((2,),True),((2,),False))
ALT=(((1,),True),((1,),False),S,((0,),False))
REPLY=((False,False),(False,True),(True,True))
N=10+len(NAMES)


def event(number,cycle,menu,req):
    return dict(id=str(number),cycle=cycle,current=menu[0],policy="test fixture only",
                atoms=[(number*(i+1)+i//3)%17 for i in range(N)],
                grid=[dict(cell=j,strategy=ref,run={"req":r})
                      for j,(ref,r) in enumerate(zip(menu,req,strict=True))])


def learn(model,e):
    p=plan(e["current"])
    exp=[model.forecast(p,plan(o["strategy"]),e["atoms"]) for o in e["grid"][1:]]
    model.receive(e,exp)
    return learn_receipts(e,"current",S,e["cycle"])


class TestQuestions(unittest.TestCase):
    def test_feasible_support(self):
        self.assertEqual(legal_labels([False,False]),[1,2])
        self.assertEqual(legal_labels([False,True]),[0,1,2])
        self.assertEqual(legal_labels([True,True]),[0,1])
        f={"mixture":[.9,.03,.07]}
        p=list(answers({"expect":[f]*3},[False,False]))
        self.assertEqual(len(p),8)
        self.assertAlmostEqual(sum(m for _,m in p),1)
        self.assertAlmostEqual(dict(p)[(2,2,2)],.343)

    def test_same_policy_different_syntax_is_zero(self):
        b1=(S,MENU[1],(0,-1,4,1))
        b2=(S,MENU[1],(1,-1,6,1))
        self.assertEqual(disagreement([((1,),.5,b1),((2,),.5,b2)],[([1,2],S),([5,5],S)]),0.)
        self.assertEqual(disagreement([((1,),.5,b1),((2,),.5,None)],[([1,2],S),([5,5],S)]),.25)
        self.assertEqual(reaction(b1,[1,2],MENU[2]),MENU[2])
        self.assertEqual(disagreement([([],1.,b1)],[]),0.)

    def test_factorized_fit_is_exact_for_each_reply(self):
        m=Memory(); hist=[]
        for k,menu,b,c,d in (
            (1,ALT,1,2,0),(2,MENU,0,1,2),(3,MENU,1,1,2),
            (4,MENU,2,0,1),(5,ALT,1,1,2),(6,MENU,0,0,2),(7,ALT,1,2,0)):
            hist.extend(learn(m,event(k,0,menu,[REPLY[i] for i in (1,b,c,d)])))
        old=event(8,1,ALT,[REPLY[i] for i in (1,2,0,2)])
        fresh=learn(m,old)
        snapshot=(dict(m.events),{k:v[:] for k,v in m.examined.items()})
        goal=event(20,1,MENU,[REPLY[1]]*4)
        frame=dict(id=goal["id"],point=dict(atoms=goal["atoms"]))
        spec=dict(expect=[m.forecast(S,q,goal["atoms"]) for q in MENU[1:]])
        projected=View(m,hist+fresh,1).project(spec,frame,REPLY[1])
        self.assertEqual(len(projected),27)
        self.assertAlmostEqual(sum(p for _,p,_ in projected),1.0)
        for ys,_,rule in projected:
            other=clone(m); reply=event(20,1,MENU,[REPLY[1]]+[REPLY[j] for j in ys])
            now=fresh+learn(other,reply)
            q,_=suggest(other,hist+now,now,1,"calibrated")
            self.assertEqual(code(q),rule)
        self.assertEqual((dict(m.events),dict(m.examined)),snapshot)
        self.assertNotIn("20",m.events)

    def test_new_pair_can_add_behavior_not_in_old_recipe(self):
        m=Memory()
        e=event(2,0,MENU,[REPLY[0]]*4)
        spec=dict(expect=[m.forecast(S,q,e["atoms"]) for q in MENU[1:]])
        r=dict(id=e["id"],point=dict(atoms=e["atoms"]))
        f=View(m,[],0).project(spec,r,REPLY[0])
        self.assertIsNone(dict((y,p) for y,_,p in f)[(1,1,1)])
        self.assertEqual(dict((y,p) for y,_,p in f)[(1,2,1)],(S,MENU[2],None))
        self.assertEqual(len(m.events),0)


if __name__=="__main__":
    unittest.main()
